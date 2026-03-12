import os
import sys
import subprocess
import platform

def run_command(command, description):
    print(f"\n>>> {description}")
    print(f"Running: {' '.join(command)}")
    try:
        # Use shell=True for Windows compatibility if needed, but list format is generally safer
        subprocess.check_call(command)
    except subprocess.CalledProcessError as e:
        print(f"\n[!] Error during {description}: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"\n[!] Could not find command: {command[0]}. Is Python in your PATH?")
        sys.exit(1)

def main():
    print("="*60)
    print("   OneBit Quantiser: Windows & 4GB GPU Optimized Setup")
    print("="*60)
    
    # 1. Install dependencies
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], "Installing dependencies")

    # 2. Check for CUDA (important for 4GB GPU usage)
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        device = "cuda" if has_cuda else "cpu"
        if has_cuda:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"Detected GPU: {gpu_name} ({gpu_mem:.1f} GB)")
            if gpu_mem < 3.5:
                print("[!] WARNING: Your GPU has less than 4GB of VRAM. Quantization may be tight.")
        else:
            print("[!] WARNING: No CUDA GPU detected. Running on CPU (this will be VERY slow).")
    except ImportError:
        print("[!] torch not installed properly.")
        sys.exit(1)

    # 3. Run the orchestration pipeline
    # Defaulting to Qwen-0.8B as it fits perfectly within 4GB VRAM
    model_id = "Qwen/Qwen3.5-0.8B"
    print(f"\nTargeting Model: {model_id}")
    
    pipeline_cmd = [
        sys.executable, 
        "run_pipeline.py", 
        "--model-id", model_id, 
        "--device", device
    ]
    
    # Note: run_pipeline.py internally calls download_model.py, quantize_ptqtp.py, etc.
    run_command(pipeline_cmd, "Running full quantization pipeline")

    print("\n" + "="*60)
    print("🚀 SUCCESS: Everything is set up and the model is quantized!")
    print(f"Your quantized HF-compatible model is in: ./models/Qwen3.5-0.8B-ptqtp-hf")
    print("="*60)

if __name__ == "__main__":
    main()
