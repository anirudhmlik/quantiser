#!/usr/bin/env python3
"""
Inference script for PTQTP-quantized Qwen3.5-0.8B.

Loads the quantized model (trit-planes + scales + non-quantized weights)
and runs text generation.
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM

from bitnet.ptqtp import reconstruct_weight
from bitnet.quantization_utils import unpack_ternary


def load_quantized_model(
    model_path: str,
    quant_path: str,
    device: torch.device,
):
    """
    Load model with PTQTP-quantized weights reconstructed.

    Args:
        model_path: Path to original model (for config, tokenizer, architecture)
        quant_path: Path to quantized model directory
        device: Target device

    Returns:
        model: Model with reconstructed quantized weights
        tokenizer: Tokenizer
    """
    print(f"Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print(f"Loading model architecture from {model_path}...")
    # Explicitly load as CausalLM so we get the generate() method
    # AutoModelForCausalLM fails due to multimodal config
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    # Actually, we need to extract the text config:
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

    # Load quantized layers
    quant_layers_path = os.path.join(quant_path, "quantized_layers.pt")
    print(f"Loading quantized layers from {quant_layers_path}...")
    quant_data = torch.load(quant_layers_path, map_location="cpu", weights_only=False)

    # Load non-quantized weights
    non_quant_path = os.path.join(quant_path, "non_quantized_weights.pt")
    print(f"Loading non-quantized weights from {non_quant_path}...")
    non_quant_weights = torch.load(non_quant_path, map_location="cpu", weights_only=False)

    # Replace quantized layer weights with reconstructed ones
    print("Reconstructing quantized weights...")
    for name, qdata in quant_data.items():
        # Unpack trit-planes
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

        # Map multimodal prefix to causal LM prefix
        mapped_name = name
        if mapped_name.startswith("language_model."):
            mapped_name = mapped_name.replace("language_model.", "model.", 1)

        # Find and replace the weight in the model
        parts = mapped_name.split(".")
        module = model
        try:
            for part in parts:
                module = getattr(module, part)
            module.weight.data = W_reconstructed.to(torch.float16)
        except AttributeError as e:
            print(f"Warning: Could not set quantized weight {mapped_name}: {e}")

    # Load non-quantized weights
    for name, weight in non_quant_weights.items():
        # Map or skip
        if name.startswith("visual.") or name.startswith("vision"):
            continue  # Skip vision encoder
            
        mapped_name = name
        if mapped_name.startswith("language_model."):
            mapped_name = mapped_name.replace("language_model.", "model.", 1)
        elif mapped_name == "lm_head.weight" or mapped_name == "lm_head.weight":
            # lm_head is already at root in CausalLM
            pass

        parts = mapped_name.split(".")
        obj = model
        try:
            for part in parts[:-1]:
                obj = getattr(obj, part)
            param_name = parts[-1]
            getattr(obj, param_name).data = weight.to(torch.float16)
        except AttributeError as e:
            print(f"Warning: Could not set non-quantized weight {mapped_name}: {e}")

    model = model.to(device)
    model.eval()

    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 20,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Generate text using the quantized model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_time = time.time() - start

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    num_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
    tokens_per_sec = num_tokens / gen_time if gen_time > 0 else 0

    print(f"\n[Generated {num_tokens} tokens in {gen_time:.2f}s "
          f"({tokens_per_sec:.1f} tok/s)]")

    return generated


def main():
    parser = argparse.ArgumentParser(description="Run PTQTP-quantized model")
    parser.add_argument(
        "--model-path",
        type=str,
        default="./models/falcon-rw-1b-original",
        help="Path to original model (for tokenizer + architecture)",
    )
    parser.add_argument(
        "--quant-path",
        type=str,
        default="./models/falcon-rw-1b-1.58bit",
        help="Path to quantized model directory",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain the theory of relativity in simple terms:",
        help="Input prompt",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: 'auto', 'cuda', 'mps', or 'cpu'",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode — enter prompts in a loop",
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

    # Load model
    model, tokenizer = load_quantized_model(args.model_path, args.quant_path, device)
    print("Model loaded successfully!\n")

    if args.interactive:
        print("Interactive mode. Type 'quit' to exit.\n")
        while True:
            prompt = input(">>> ")
            if prompt.lower() in ("quit", "exit", "q"):
                break
            if not prompt.strip():
                continue
            response = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                device=device,
            )
            print(f"\n{response}\n")
    else:
        print(f"Prompt: {args.prompt}\n")
        response = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            device=device,
        )
        print(f"\nResponse:\n{response}")


if __name__ == "__main__":
    main()
