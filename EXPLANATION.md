# What is OneBit Quantiser? A Simple Explanation

This project revolves around a fascinating new discovery in Artificial Intelligence (AI): **We can make AI models drastically smaller and faster without making them dumber.**

## The Problem
Normally, large language models (like ChatGPT or Falcon) store their "brain power" (weights) using highly precise numbers (16-bit floating-point numbers). Imagine this as storing billions of numbers that look like `0.145892`. Operating with all these complex decimals takes a **massive** amount of memory and computational power.

## The Solution: 1.58-bit "Ternary" AI
Recent research (like the "BitNet b1.58" paper by Microsoft) proved something shocking: we don't actually need all those complex decimals. We can round the AI's entire brain into just **three options**: 
- `-1`
- `0`
- `1`

By replacing complex math with simple additions and subtractions of 1s and 0s, the AI runs exponentially faster, consumes significantly less electricity, and takes up a fraction of the memory—while remaining almost as smart.

---

# What We Built Here

We built a complete, automated toolkit that takes the **Falcon-RW-1B** AI model from HuggingFace and squashes its brain into this ultra-efficient `-1, 0, 1` format.

We created two distinct methods ("Phases") to accomplish this:

### Method 1: The "Math Trick" (PTQTP)
*(Post-Training Quantization to Trit-Planes)*

Instead of retraining the AI from scratch, this method mathematically optimizes the existing weights into a new ternary format. According to the [PTQTP paper](https://arxiv.org/html/2509.16989v1), we decompose a standard high-precision weight matrix **W** into two "trit-planes" **T¹** and **T²** along with scaling coefficients **α**:

1. **The Core Formula:** 
   We want the approximation **Ŵ** to equal:
   `Ŵ = diag(α¹)·T¹ + diag(α²)·T²`
   where each `T ∈ {-1, 0, 1}` and `α ∈ ℝ`

2. **Group-wise Optimization:**
   Instead of applying this to the whole matrix at once, we chop the matrix up into groups (we use `G=128`). We reshape **W** from `n × d` down to `(nd/G) × G`.

3. **Ridge Regression (The Math):**
   To find the perfect `α` scalars that minimize the error between the real weights **W** and our target trit-planes `T`, we use a closed-form ridge regression calculation across the group:
   `α_j = (S_j^T S_j + λI)^(-1) S_j^T w_j`
   
   Here, we introduce a regularization parameter `λ` (we use `0.01`) to handle instances where the condition number is poor.

4. **Iterative Exhaustive Search:**
   Once we have `α`, we iteratively search through all 9 possible combinations of `({-1,0,1}²)` for every single element in `T¹` and `T²` to find the combination that results in the smallest loss. We repeat this cycle until the difference between iterations drops below `ε = 1e-4` (usually taking < 50 steps).

### Method 2: The "Re-Education" (QAT)
*(Quantization-Aware Training using BitLinear)*

If the mathematical trick isn't accurate enough, we fall back to Quantization-Aware Training (QAT). This method introduces a proxy layer called `BitLinear` that replaces the standard PyTorch `nn.Linear` layers, as outlined in the [BitNet b1.58 paper](https://arxiv.org/abs/2402.17764).

1. **Lambda Warmup:**
   You cannot just snap the weights to `-1, 0, 1` and train it. The shock destroys the network. We implement a factor `λ` that starts at `0` and slowly climbs to `1.0` during the first half of training:
   `λ = min(2 * current_step / total_steps, 1.0)`

2. **The Quantization Operation:**
   During the forward pass, we quantize the weights using the Absolute Mean as our scaler `γ`:
   `γ = 1 / mean(abs(W))`
   `W_scaled = W * γ * λ`
   `W_quantized = Round(Clamp(W_scaled, -1, 1))`

3. **Straight-Through Estimator (STE):**
   The `Round()` function is not mathematically differentiable (it has a gradient of 0 everywhere except the steps where it is infinite). Because of this, standard backpropagation fails. We bypass this using the **Straight-Through Estimator**, which tricks PyTorch into passing the gradient from `W_quantized` directly back to `W` during the backward pass entirely unchanged!

By running this loop over billions of tokens of text (like the `HuggingFaceFW/fineweb-edu` dataset), the real underlying FP16 weights arrange themselves so that when they are abruptly clamped down to {-1,0,1}, they still yield highly accurate predictions.

---

# What the Files Do (Plain English)

Here is a simple breakdown of the main tools we built for you:

*   `run_pipeline.py`
    *   **What it is:** The Master Orchestrator.
    *   **What it does:** You run this one script, and it automatically downloads the AI, squashes it, measures how smart it is, and exports it so you can use it. It's your "one-click" button.
*   `download_model.py`
    *   **What it does:** Downloads the original, heavy Falcon AI model from the internet so we have something to work with.
*   `quantize_ptqtp.py`
    *   **What it does:** Executes Method 1 (The Math Trick). It cuts through the Falcon model layer-by-layer and packs its weights into 1.58-bit format.
*   `evaluate.py`
    *   **What it does:** The Examiner. It tests the heavy AI, then tests the squashed AI, and prints out a "Perplexity" score. This tells you exactly how much intelligence was lost during the squashing process.
*   `export_hf.py`
    *   **What it does:** The Translator. In order to actually plug this squashed AI brain into software, it needs to be packaged in an industry-standard format. This script packages our `-1, 0, 1` brain so it's readable by Microsoft's ultra-fast engine (`bitnet.cpp`).
*   `train.py` & `convert_to_bitlinear.py`
    *   **What they do:** These handle Method 2 (The Re-Education). They swap out the old brain parts for new "BitLinear" parts and train the brain to get smarter using the new format.

---

# How to Actually Use This

The system was designed so you don't need to touch the complex individual files.

1.  Put this entire folder onto your powerful computer with the GPUs.
2.  Install the required software: `pip install -r requirements.txt`
3.  Let the Master Orchestrator do the heavy lifting:
    ```bash
    python run_pipeline.py --device cuda
    ```
4.  Sit back and wait. It will output a file called `pipeline_execution.log` that tells you exactly what is happening in real-time.

When it finishes, you will be holding an ultra-lightweight, blazing-fast Falcon AI that you can run effortlessly on regular computers!
