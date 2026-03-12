# OneBit Quantiser: PTQTP Pipeline for Falcon-RW-1B

This repository contains the pipeline necessary to quantize the `tiiuae/falcon-rw-1b` model exactly to a 1.58-bit ternary representation `{-1, 0, 1}` using Post-Training Quantization to Trit-Planes (PTQTP). The method relies only on the model weights without needing any calibration data or fine-tuning, solving optimization analytically over sub-groups of size `G=128`.

## Setup
On your GPU machine, install the requirements:
```bash
pip install -r requirements.txt
```

## 🚀 The One-Click End-to-End Pipeline
We have created a single orchestration script that will automatically run through the entire process, including downloading the model, executing the PTQTP quantization, exporting it to the HuggingFace format, running evaluation benchmarks, and logging all metrics seamlessly.

```bash
python run_pipeline.py --device cuda
```
*(If you want to additionally run the Phase 2 QAT fine-tuning, simply add `--run-qat` to the command).*

This will log all output and metrics across the pipeline into `pipeline_execution.log`.
You can also run the steps individually below.

## Step 1: Download Model Weights
Download the original Falcon-RW-1B huggingface model:
```bash
python download_model.py --model-id tiiuae/falcon-rw-1b --output-dir ./models/falcon-rw-1b-original
```

## Step 2: Run PTQTP Quantization
This script computes the 1.58-bit trit-planes across all Attention (Q, K, V, O) and MLP linear layers.
If run on a GPU (`--device cuda`), it resolves much faster than on consumer CPU/MPS architectures.

```bash
python quantize_ptqtp.py \
    --model-path ./models/falcon-rw-1b-original \
    --output-dir ./models/falcon-rw-1b-1.58bit \
    --device cuda \
    --verbose
```
*(By default, this will run for `max_iter=50` iterations per layer, stopping early on mathematical convergence).*

## Step 3: Evaluate PTQTP Model Perplexity (Optional)
Score the perplexity against text data (WikiText-2 by default) and compare against FP16. High-quality 1.58-bit retention occurs here!
```bash
python evaluate.py --eval-original --device cuda
```

## Step 4: Export to Standard HF Format for bitnet.cpp
`bitnet.cpp` (the optimized inference engine) expects traditional `nn.Linear` layers structured under a standard HF checkpoint. Our script unpacks the `{-1, 0, 1}` planes out from the packed binary format back into standard linear layers:
```bash
python export_hf.py
```
This generates `models/falcon-rw-1b-ptqtp-hf/`.

## Step 5: Inference via bitnet.cpp
At the root of this repository, we have the cloned/modified `bitnet.cpp` engine ready.
Execute the build pipeline via python:
```bash
python bitnet-cpp/setup_env.py --hf-repo ./models/falcon-rw-1b-ptqtp-hf -q i2_s
```
This will compile the C++ `i2_s` kernels natively explicitly tailored for Falcon tensor sizes and execute local text generation inferences.

# Phase 2: QAT Fine-Tuning (Alternative path)
If the mathematically derived PTQTP planes aren't high-quality enough for your specific Falcon 1B use case, you can fine-tune the 1.58-bit model over large text datasets (like HuggingFaceFW/fineweb-edu) using Quantization-Aware Training (QAT).

To execute the BitLinear STE training loop over the Falcon layers:
```bash
python train.py --model-path ./models/falcon-rw-1b-original --output-dir ./models/falcon-rw-1b-qat --device cuda --max-steps 5000
```
This script dynamically sets and warms up a `lambda_factor` per the BitNet b1.58 paper to slowly step the weights into `-1,0,1` ternary planes and evaluates gradients through a straight-through-estimator. 
