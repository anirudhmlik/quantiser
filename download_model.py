#!/usr/bin/env python3
"""Download Qwen3.5-0.8B model from HuggingFace Hub."""

import argparse
import os
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Download Qwen3.5-0.8B model")
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3.5-0.8B",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/qwen3.5-0.8b-original",
        help="Directory to save model",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace token (or set HF_TOKEN env var)",
    )
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")

    print(f"Downloading {args.model_id} to {args.output_dir}...")
    snapshot_download(
        repo_id=args.model_id,
        local_dir=args.output_dir,
        token=token,
        ignore_patterns=["*.gguf", "*.ggml"],  # skip GGUF files if any
    )
    print(f"Done! Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
