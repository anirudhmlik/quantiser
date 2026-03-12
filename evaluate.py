#!/usr/bin/env python3
"""
Evaluation script for PTQTP-quantized Qwen3.5-0.8B.

Computes perplexity on WikiText-2 and reports model size comparison.
"""

import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from datasets import load_dataset

from bitnet.ptqtp import reconstruct_weight
from bitnet.quantization_utils import unpack_ternary


def load_quantized_model(model_path, quant_path, device):
    """Load model with reconstructed quantized weights (same as inference.py)."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(config, "text_config"):
        text_config = config.text_config
    else:
        text_config = config

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=text_config,
        dtype=torch.float16,
        trust_remote_code=True,
        device_map=None,
    )

    # Load and reconstruct quantized weights
    quant_layers_path = os.path.join(quant_path, "quantized_layers.pt")
    if os.path.exists(quant_layers_path):
        quant_data = torch.load(quant_layers_path, map_location="cpu", weights_only=False)

        for name, qdata in quant_data.items():
            T1_flat = unpack_ternary(
                qdata["T1_packed"],
                qdata["n_groups"] * qdata["group_size"],
                qdata["T1_pad"],
            )
            T2_flat = unpack_ternary(
                qdata["T2_packed"],
                qdata["n_groups"] * qdata["group_size"],
                qdata["T2_pad"],
            )

            T1 = T1_flat.reshape(qdata["n_groups"], qdata["group_size"])
            T2 = T2_flat.reshape(qdata["n_groups"], qdata["group_size"])

            quant_result = {
                "T1": T1,
                "T2": T2,
                "alpha": qdata["alpha"],
                "orig_shape": tuple(qdata["orig_shape"]),
                "d_padded": qdata["d_padded"],
                "padded": qdata["padded"],
                "pad_size": qdata["pad_size"],
                "n_groups": qdata["n_groups"],
                "group_size": qdata["group_size"],
            }

            W_reconstructed = reconstruct_weight(quant_result)

            parts = name.split(".")
            module = model
            for part in parts:
                module = getattr(module, part)
            module.weight.data = W_reconstructed.to(torch.float16)

        # Load non-quantized weights
        non_quant_path = os.path.join(quant_path, "non_quantized_weights.pt")
        if os.path.exists(non_quant_path):
            non_quant_weights = torch.load(
                non_quant_path, map_location="cpu", weights_only=False
            )
            for wname, weight in non_quant_weights.items():
                parts = wname.split(".")
                obj = model
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                param_name = parts[-1]
                getattr(obj, param_name).data = weight.to(torch.float16)

    model = model.to(device)
    model.eval()
    return model, tokenizer


def compute_perplexity(
    model,
    tokenizer,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_length: int = 2048,
    stride: int = 512,
    device: torch.device = torch.device("cpu"),
    max_samples: int = None,
) -> float:
    """
    Compute perplexity using sliding window approach.

    Args:
        model: Language model
        tokenizer: Tokenizer
        dataset_name: HuggingFace dataset name
        dataset_config: Dataset configuration
        split: Dataset split
        max_length: Maximum sequence length
        stride: Sliding window stride
        device: Compute device
        max_samples: Limit number of samples (for quick testing)

    Returns:
        Perplexity score
    """
    print(f"\nLoading {dataset_name}/{dataset_config} ({split})...")
    dataset = load_dataset(dataset_name, dataset_config, split=split)

    # Concatenate all text
    text = "\n\n".join([item["text"] for item in dataset if item["text"].strip()])

    if max_samples:
        text = text[: max_samples * max_length]

    print(f"Tokenizing ({len(text)} chars)...")
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)

    seq_len = input_ids.size(1)
    print(f"Total tokens: {seq_len}")

    nlls = []
    num_tokens = 0

    for begin_loc in tqdm(
        range(0, seq_len - 1, stride), desc="Computing perplexity"
    ):
        end_loc = min(begin_loc + max_length, seq_len)
        target_len = end_loc - begin_loc - 1

        input_chunk = input_ids[:, begin_loc:end_loc]

        with torch.no_grad():
            outputs = model(input_chunk)
            logits = outputs.logits

        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_chunk[:, 1:].contiguous()

        # Only compute loss on the non-overlapping part (after stride)
        if begin_loc > 0:
            # Only count loss for tokens beyond the overlap
            loss_start = max_length - stride - 1
            if loss_start < 0:
                loss_start = 0
        else:
            loss_start = 0

        loss_logits = shift_logits[:, loss_start:, :]
        loss_labels = shift_labels[:, loss_start:]

        loss = torch.nn.functional.cross_entropy(
            loss_logits.reshape(-1, loss_logits.size(-1)),
            loss_labels.reshape(-1),
            reduction="sum",
        )

        nlls.append(loss.item())
        num_tokens += loss_labels.numel()

        if end_loc >= seq_len:
            break

    ppl = math.exp(sum(nlls) / num_tokens)
    return ppl


def main():
    parser = argparse.ArgumentParser(description="Evaluate quantized model")
    parser.add_argument(
        "--model-path",
        type=str,
        default="./models/falcon-rw-1b-original",
        help="Path to original model",
    )
    parser.add_argument(
        "--quant-path",
        type=str,
        default="./models/falcon-rw-1b-1.58bit",
        help="Path to quantized model (leave empty for original)",
    )
    parser.add_argument(
        "--eval-original",
        action="store_true",
        help="Also evaluate the original (unquantized) model",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="wikitext",
        help="Dataset name",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default="wikitext-2-raw-v1",
        help="Dataset config",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=512,
        help="Sliding window stride",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit samples for quick testing",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: 'auto', 'cuda', 'mps', or 'cpu'",
    )
    args = parser.parse_args()

    # Determine device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    results = {}

    # Evaluate original model
    if args.eval_original:
        print("\n" + "=" * 60)
        print("Evaluating ORIGINAL model")
        print("=" * 60)

        model_orig = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to(device)
        model_orig.eval()

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=True
        )

        ppl_orig = compute_perplexity(
            model_orig, tokenizer,
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            max_length=args.max_length,
            stride=args.stride,
            device=device,
            max_samples=args.max_samples,
        )
        results["original_perplexity"] = ppl_orig
        print(f"\nOriginal model perplexity: {ppl_orig:.2f}")

        # Compute size
        orig_size = sum(p.numel() * 2 for p in model_orig.parameters())
        results["original_size_mb"] = orig_size / 1e6
        print(f"Original model size (FP16): {orig_size / 1e6:.1f} MB")

        del model_orig
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # Evaluate quantized model
    if args.quant_path and os.path.exists(
        os.path.join(args.quant_path, "quantized_layers.pt")
    ):
        print("\n" + "=" * 60)
        print("Evaluating QUANTIZED model")
        print("=" * 60)

        model_quant, tokenizer = load_quantized_model(
            args.model_path, args.quant_path, device
        )

        ppl_quant = compute_perplexity(
            model_quant, tokenizer,
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            max_length=args.max_length,
            stride=args.stride,
            device=device,
            max_samples=args.max_samples,
        )
        results["quantized_perplexity"] = ppl_quant
        print(f"\nQuantized model perplexity: {ppl_quant:.2f}")

        # Load size info from metadata
        meta_path = os.path.join(args.quant_path, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                metadata = json.load(f)
            results["quantized_size_mb"] = metadata.get("packed_size_mb", "N/A")
            results["compression_ratio"] = metadata.get("compression_ratio", "N/A")
            results["mean_approx_error"] = metadata.get("mean_error", "N/A")

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    # Save results
    if args.quant_path:
        results_path = os.path.join(args.quant_path, "eval_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
