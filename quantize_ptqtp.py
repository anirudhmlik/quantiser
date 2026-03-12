#!/usr/bin/env python3
"""
PTQTP Quantization Pipeline for Qwen3.5-0.8B

Loads the pretrained model, applies PTQTP quantization to all linear layers
in attention and FFN blocks, and saves the quantized representation.
"""

import argparse
import gc
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoConfig

from bitnet.ptqtp import ptqtp_quantize_layer, reconstruct_weight
from bitnet.quantization_utils import pack_ternary, compute_model_size_fp16


# Layers to quantize (attention projections + FFN)
TARGET_LAYER_NAMES = {
    "query_key_value",
    "dense",  # self_attention.dense
    "dense_h_to_4h",
    "dense_4h_to_h",
}

# Layers to skip (embeddings, LM head, norms, vision encoder)
SKIP_PATTERNS = {"embed_tokens", "lm_head", "norm", "rotary", "visual", "vision"}


def should_quantize(name: str) -> bool:
    """Check if a named parameter should be quantized."""
    # Skip if matches any skip pattern
    for skip in SKIP_PATTERNS:
        if skip in name:
            return False
    # Quantize if it's a target linear layer
    for target in TARGET_LAYER_NAMES:
        if target in name and "weight" in name:
            return True
    return False


def get_linear_layers(model) -> dict:
    """Get all linear layers that should be quantized."""
    layers = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            # Check if this layer should be quantized
            weight_name = f"{name}.weight"
            if should_quantize(weight_name):
                layers[name] = module
    return layers


def main():
    parser = argparse.ArgumentParser(description="PTQTP quantization for Falcon-RW-1B")
    parser.add_argument(
        "--model-path",
        type=str,
        default="./models/falcon-rw-1b-original",
        help="Path to pretrained model (local dir or HF model ID)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/falcon-rw-1b-1.58bit",
        help="Directory to save quantized model",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        help="Group size for block-wise quantization (default: 128)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=50,
        help="Maximum optimization iterations (default: 50)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-4,
        help="Convergence tolerance (default: 1e-4)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: 'auto', 'cuda', 'mps', or 'cpu'",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only quantize first 2 layers (for testing)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-iteration progress",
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
    print(f"Loading model from {args.model_path}...")

    # Load model 
    # Use AutoModelForCausalLM which maps to the correct class automatically
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.float16,
        trust_remote_code=True,
    )
    model = model.to(device)

    # Get original model size
    orig_size = compute_model_size_fp16(model)
    print(f"Original model size (FP16): {orig_size / 1e6:.1f} MB")

    # Find layers to quantize
    linear_layers = get_linear_layers(model)
    total_layers = len(linear_layers)
    print(f"Found {total_layers} linear layers to quantize")

    if args.dry_run:
        # Only quantize first 2 layers
        layer_names = list(linear_layers.keys())[:2]
        linear_layers = {k: linear_layers[k] for k in layer_names}
        print(f"Dry run: only quantizing {len(linear_layers)} layers")

    # Quantize each layer
    quant_results = {}
    total_start = time.time()
    errors = []

    for i, (name, module) in enumerate(
        tqdm(linear_layers.items(), desc="Quantizing layers")
    ):
        W = module.weight.data.clone()

        if device.type == "mps":
            # Do computation on CPU for MPS compatibility with complex ops
            W = W.cpu()

        layer_start = time.time()

        T1, T2, alpha, error, meta = ptqtp_quantize_layer(
            W,
            G=args.group_size,
            T_max=args.max_iter,
            epsilon=args.epsilon,
        )

        layer_time = time.time() - layer_start
        errors.append(error)

        result = {
            "T1": T1,
            "T2": T2,
            "alpha": alpha,
            "approx_error": error,
            "converged_iter": args.max_iter, # We don't track true iters in basic version
            "group_size": meta["group_size"],
            "orig_shape": meta["orig_shape"],
            "d_padded": meta["d_padded"],
            "padded": meta["padded"],
            "pad_size": meta["pad_size"],
            "n_groups": meta["n_groups"],
        }

        if args.verbose or (i + 1) % 10 == 0 or i == 0:
            print(
                f"  [{i+1}/{len(linear_layers)}] {name}: "
                f"shape={list(W.shape)}, "
                f"error={result['approx_error']:.6f}, "
                f"time={layer_time:.1f}s"
            )

        quant_results[name] = result

        # Free memory
        del W
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_time = time.time() - total_start

    # Summary
    print(f"\n{'='*60}")
    print(f"Quantization complete in {total_time:.1f}s")
    print(f"Layers quantized: {len(quant_results)}")
    print(f"Mean relative error: {sum(errors)/len(errors):.6f}")
    print(f"Max relative error: {max(errors):.6f}")
    print(f"Min relative error: {min(errors):.6f}")

    # Save quantized model
    os.makedirs(args.output_dir, exist_ok=True)

    # Save quantization results (trit-planes, alphas, metadata)
    quant_save = {}
    packed_size = 0

    for name, result in tqdm(quant_results.items(), desc="Packing & saving"):
        T1_packed, T1_pad = pack_ternary(result["T1"])
        T2_packed, T2_pad = pack_ternary(result["T2"])

        quant_save[name] = {
            "T1_packed": T1_packed,
            "T1_pad": T1_pad,
            "T2_packed": T2_packed,
            "T2_pad": T2_pad,
            "alpha": result["alpha"],
            "group_size": result["group_size"],
            "orig_shape": list(result["orig_shape"]),
            "d_padded": result["d_padded"],
            "n_groups": result["n_groups"],
            "padded": result["padded"],
            "pad_size": result["pad_size"],
            "approx_error": result["approx_error"],
        }

        # Compute packed size
        packed_size += T1_packed.numel()  # bytes (uint8)
        packed_size += T2_packed.numel()
        packed_size += result["alpha"].numel() * 2  # FP16

    # Save as single torch file
    save_path = os.path.join(args.output_dir, "quantized_layers.pt")
    torch.save(quant_save, save_path)
    print(f"\nQuantized layers saved to {save_path}")

    # Save metadata
    metadata = {
        "model_path": args.model_path,
        "group_size": args.group_size,
        "max_iter": args.max_iter,
        "epsilon": args.epsilon,
        "total_layers": len(quant_results),
        "mean_error": sum(errors) / len(errors),
        "max_error": max(errors),
        "quantization_time_s": total_time,
        "layer_names": list(quant_results.keys()),
        "orig_size_mb": orig_size / 1e6,
        "packed_size_mb": packed_size / 1e6,
        "compression_ratio": orig_size / max(packed_size, 1),
    }

    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {meta_path}")

    # Copy config and tokenizer from original model
    config_src = os.path.join(args.model_path, "config.json")
    if os.path.exists(config_src):
        import shutil

        shutil.copy2(config_src, os.path.join(args.output_dir, "config.json"))

    # Also save non-quantized weights (embeddings, LM head, norms)
    non_quant_state = {}
    for name, param in model.named_parameters():
        if not should_quantize(name):
            non_quant_state[name] = param.data.cpu()

    non_quant_path = os.path.join(args.output_dir, "non_quantized_weights.pt")
    torch.save(non_quant_state, non_quant_path)
    print(f"Non-quantized weights saved to {non_quant_path}")

    # Size comparison
    quant_file_size = os.path.getsize(save_path)
    non_quant_file_size = os.path.getsize(non_quant_path)
    total_quant_size = quant_file_size + non_quant_file_size

    print(f"\n{'='*60}")
    print("Size Comparison:")
    print(f"  Original model (FP16): {orig_size / 1e6:.1f} MB")
    print(f"  Quantized layers (packed): {quant_file_size / 1e6:.1f} MB")
    print(f"  Non-quantized weights: {non_quant_file_size / 1e6:.1f} MB")
    print(f"  Total quantized model: {total_quant_size / 1e6:.1f} MB")
    print(f"  Compression ratio: {orig_size / total_quant_size:.1f}x")


if __name__ == "__main__":
    main()
