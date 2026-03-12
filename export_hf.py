#!/usr/bin/env python3
"""
Export PTQTP quantized model to standard HuggingFace format.

`bitnet.cpp` requires a standard HuggingFace model checkpoint to convert it
into its highly optimized `I2_S` GGUF format. This script takes our custom
packed PTQTP format (`quantized_layers.pt`), reconstructs the ternary
weights into standard linear layers, and saves the full model using
`save_pretrained()`.
"""

import argparse
import os
import torch
from inference import load_quantized_model


def main():
    parser = argparse.ArgumentParser(description="Export PTQTP model to standard HF format")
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
        help="Path to our custom packed quantized model",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/falcon-rw-1b-ptqtp-hf",
        help="Directory to save the standard HF formatted model",
    )
    args = parser.parse_args()

    device = torch.device("cpu")  # Exporting doesn't need GPU
    print(f"Loading packed quantized model from {args.quant_path}...")
    
    # load_quantized_model reconstructs the ternary weights into the CausalLM
    model, tokenizer = load_quantized_model(args.model_path, args.quant_path, device)
    
    print(f"Saving standard HF model to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save tokenizer and model
    tokenizer.save_pretrained(args.output_dir)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    
    print("\nExport complete!")
    print(f"You can now feed this directory `{args.output_dir}` to bitnet.cpp via:")
    print(f"  python setup_env.py --hf-repo {os.path.abspath(args.output_dir)} -q i2_s")

if __name__ == "__main__":
    main()
