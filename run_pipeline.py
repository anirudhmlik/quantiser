import argparse
import subprocess
import time
import os
import sys

def run_command(command, step_name, log_file):
    print(f"\n{'='*80}")
    print(f"🚀 STARTING STEP: {step_name}")
    print(f"Executing: {' '.join(command)}")
    print(f"{'='*80}")
    
    start_time = time.time()
    
    with open(log_file, "a") as f:
        f.write(f"\n\n{'='*80}\n")
        f.write(f"STEP: {step_name}\n")
        f.write(f"COMMAND: {' '.join(command)}\n")
        f.write(f"{'='*80}\n\n")
        
    # Run the command and print output continuously, while also logging it
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    with open(log_file, "a") as f:
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
            
    process.wait()
    
    end_time = time.time()
    duration = end_time - start_time
    
    if process.returncode != 0:
        print(f"\n❌ ERROR: Step '{step_name}' failed with exit code {process.returncode} after {duration:.2f}s.")
        print(f"Check {log_file} for full details.")
        sys.exit(process.returncode)
    else:
        print(f"\n✅ SUCCESS: Step '{step_name}' completed in {duration:.2f}s.")
        with open(log_file, "a") as f:
            f.write(f"\n✅ SUCCESS: Step completed in {duration:.2f}s.\n")


def main():
    parser = argparse.ArgumentParser(description="End-to-End OneBit Quantisation Pipeline")
    parser.add_argument("--model-id", type=str, default="tiiuae/falcon-rw-1b", help="HuggingFace model ID")
    parser.add_argument("--device", type=str, default="cuda", help="Execution device (cuda for GPUs)")
    parser.add_argument("--run-qat", action="store_true", help="Also run Phase 2 QAT fine-tuning")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading if already downloaded")
    parser.add_argument("--log-file", type=str, default="pipeline_execution.log", help="Path to log file")
    
    args = parser.parse_args()
    
    # Setup paths based on model ID
    model_name = args.model_id.split("/")[-1]
    orig_dir = f"./models/{model_name}-original"
    ptq_dir = f"./models/{model_name}-1.58bit"
    hf_export_dir = f"./models/{model_name}-ptqtp-hf"
    qat_dir = f"./models/{model_name}-qat"
    
    # Clear / initialize log file
    with open(args.log_file, "w") as f:
        f.write(f"OneBit Pipeline Execution Log - Started at {time.ctime()}\n")
        f.write(f"Target Model: {args.model_id}\n")
        f.write(f"Device: {args.device}\n")
        
    print(f"Starting pipeline orchestration. Logging all output to: {args.log_file}")
    
    # STEP 1: Download
    if not args.skip_download:
        run_command(
            [sys.executable, "download_model.py", "--model-id", args.model_id, "--output-dir", orig_dir],
            "Download Original Model",
            args.log_file
        )
    else:
        print("\n⏭️ SKIPPING STEP: Download Model")

    # STEP 2: PTQTP Quantization
    run_command(
        [sys.executable, "quantize_ptqtp.py", "--model-path", orig_dir, "--output-dir", ptq_dir, "--device", args.device, "--verbose"],
        "Phase 1: PTQTP Quantization to 1.58-bit",
        args.log_file
    )
    
    # STEP 3: Export to standard HF format
    run_command(
        [sys.executable, "export_hf.py", "--model-path", orig_dir, "--quant-path", ptq_dir, "--output-dir", hf_export_dir],
        "Export PTQTP to Standard HuggingFace Format",
        args.log_file
    )
    
    # STEP 4: Evaluation (compare perplexity of original vs quantized)
    run_command(
        [sys.executable, "evaluate.py", "--model-path", orig_dir, "--quant-path", ptq_dir, "--eval-original", "--device", args.device],
        "Evaluate Perplexity and Model Size Comparison",
        args.log_file
    )
    
    # STEP 5: Phase 2 QAT (Optional)
    if args.run_qat:
        run_command(
            [sys.executable, "train.py", "--model-path", orig_dir, "--output-dir", qat_dir, "--device", args.device, "--max-steps", "5000"],
            "Phase 2: QAT Fine-tuning (BitLinear STE)",
            args.log_file
        )
        
    print(f"\n{'*'*80}")
    print("🎯 ENTIRE PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Check {args.log_file} for a complete record of metrics, sizes, and errors.")
    print(f"{'*'*80}\n")

if __name__ == "__main__":
    main()
