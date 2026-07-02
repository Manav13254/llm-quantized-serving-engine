# Adaptive Quantized LLM Serving Engine

A vLLM-based serving system exploring how quantization affects LLM inference performance on a memory-constrained GPU (6GB VRAM), including a deployable API and a concurrency fix found through load testing.

## Hardware
- GPU: NVIDIA RTX 4050 Laptop, 6GB VRAM
- Model: Qwen2.5-3B-Instruct (FP16 and AWQ versions)

## Key Findings

### 1. FP16 barely fits on this GPU
Loading the FP16 model uses **5.79GB** of the 6GB available just for weights. At the model's default context length, this leaves only enough memory for **4,096 tokens of KV cache total** — not enough to reliably handle even one full-length request. Capping the context window to 4,096 tokens gets it running, but with zero room for concurrent requests.

### 2. AWQ quantization fixes this directly
Switching to an AWQ-quantized version of the same model:
- Weight memory drops to **1.96GB**
- KV cache capacity jumps roughly **10.5x**
- Throughput improved **9-15x** across concurrency levels and prompt lengths

| Concurrency | FP16 (tok/s) | AWQ (tok/s) | Improvement |
|---|---|---|---|
| 1 | 5.34 | 49.46 | ~9x |
| 2 | 13.23 | 108.62 | ~8x |
| 4 | 20.51 | 205.46 | ~10x |
| 8 | untested (FP16 already maxed out) | 393.84 | — |

Long prompts under concurrent load showed the biggest gap: time-to-first-token went from **12 seconds (FP16) to under 1 second (AWQ)** at concurrency=4.

### 3. vLLM only helps once there's memory headroom
A naive baseline (plain HuggingFace `generate()`, no vLLM) performed **about the same as vLLM FP16** on this hardware — both were bottlenecked by the same lack of spare memory. The real advantage of vLLM only showed up once quantization freed enough memory for its batching to actually work. In other words: **the serving framework and the memory budget depend on each other** — one without the other doesn't help much.

### 4. No meaningful quality loss from quantization
Ran both models through the same 15-prompt test set (factual questions, reasoning, summarization, code, instructions). Both scored 11/12 on the auto-checkable questions, and manual review of open-ended answers showed no real difference in quality.

### 5. Found and fixed a real concurrency bug
Under load testing with 10 simultaneous users, the first version of the API failed **72% of requests**. The cause: the serving code was calling vLLM in a way that isn't safe for multiple requests at once. Switching to vLLM's async engine (the same approach vLLM's own server uses) fixed it completely — a repeat load test at the same traffic level had a 0% failure rate, with response times holding steady around 1.6-1.9 seconds even at full load.

## Project Structure
- `benchmark_fp16.py` / `benchmark_awq.py` — throughput and latency benchmarks across concurrency levels
- `benchmark_naive_hf.py` — baseline comparison without vLLM
- `generate_eval_outputs.py` / `compare_eval.py` — quality comparison between FP16 and AWQ
- `serve_api.py` — FastAPI serving endpoint (`/generate`, `/stats`, `/health`)
- `locustfile.py` — load testing setup

## Stack
vLLM, AWQ (Marlin kernel), FastAPI, Locust, PyTorch

## What's Next
Multi-LoRA adapter serving on top of the AWQ base model, with routing across multiple task-specific adapters.
