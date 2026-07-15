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

### 6. Multi-LoRA adapter serving
Trained three small LoRA adapters (rank 8, targeting attention Q/V projections, ~300 examples each) on the FP16 base model: SQL generation, dialogue summarization, and Python code completion. All three were then served simultaneously from a single AWQ model instance using vLLM's multi-LoRA support.

**Adapter effects varied by task** — a more honest and useful finding than claiming uniform improvement:
- **SQL**: correctness was already strong in the base model; the adapter mainly changed output formatting (plain SQL instead of markdown-wrapped)
- **Summarization**: shifted phrasing style to match the training data's more direct tone
- **Code**: the clearest functional improvement — the base model often started verbose, markdown-wrapped explanations and ran out of token budget before finishing; the adapter produced complete, correct, runnable code within the same budget

**Two real bugs were found and fixed while wiring up the router:**
1. Routing to the correct adapter isn't enough on its own — the adapter also needs the prompt formatted the way it was trained. A router that only picked the right adapter but passed raw user text produced poor output (a hallucinated dialogue for summarization, an unfinished non-answer for code). Fixed by having the router apply each adapter's trained prompt template automatically.
2. The summarization adapter fell into a repetition loop under greedy decoding on short inputs, a known failure mode worsened by the small (300-example) training set. Fixed with `repetition_penalty=1.2`.

**Multi-LoRA overhead**, measured with output length held constant across configs to keep the comparison fair:

| Concurrency | No adapter (tok/s) | With adapter (tok/s) | Overhead |
|---|---|---|---|
| 1 | 36.35 | 32.23 | ~11% |
| 2 | 75.83 | 68.55 | ~10% |
| 4 | 149.22 | 131.29 | ~12% |
| 8 | 275.31 | 236.64 | ~14% |

GPU memory stayed essentially flat across all runs (~5.2GB), confirming the overhead is a compute cost from the extra LoRA matrix multiplications, not a memory cost — consistent with vLLM keeping LoRA computation in a separate path from the quantized base weights.

### 7. Observability: Prometheus + Grafana
Added a `/metrics` endpoint to the FastAPI service exposing custom per-adapter metrics (request counts, latency, tokens generated) via `prometheus-client`. Because vLLM's `AsyncLLMEngine` registers its own internal metrics into the same process, the same endpoint also exposes vLLM's native engine-level stats (KV cache usage, time-to-first-token, queue depth) with no extra work.

Set up a Prometheus + Grafana stack via Docker Compose to scrape and visualize this data, with a dashboard covering:
- Request volume broken down by adapter
- Average request latency over time
- Token generation rate by adapter
- GPU KV cache usage (vLLM-native)
- Time-to-first-token (vLLM-native)

One thing worth noting: the KV cache usage gauge is a point-in-time snapshot, not an average — since requests in this setup complete in under 2 seconds, the gauge often reads 0 between scrapes even under active use. This is expected behavior for a fast-completing workload on a small model, not a bug.

![Grafana dashboard showing per-adapter request volume, latency, token throughput, and vLLM engine metrics](docs/dashboard-screenshot.png)

## Project Structure
- `benchmark_fp16.py` / `benchmark_awq.py` — throughput and latency benchmarks across concurrency levels
- `benchmark_naive_hf.py` — baseline comparison without vLLM
- `generate_eval_outputs.py` / `compare_eval.py` — quality comparison between FP16 and AWQ
- `train_lora.py` — trains a LoRA adapter for a given task (sql / summarize / code)
- `test_adapter.py` / `test_multi_lora.py` — sanity checks comparing base vs adapter output
- `benchmark_multi_lora.py` — throughput overhead of serving with vs without an adapter attached
- `serve_api.py` — single-model FastAPI serving endpoint
- `serve_api_multi_lora.py` — FastAPI endpoint with adapter routing, prompt templating, and Prometheus metrics (`/generate`, `/stats`, `/metrics`, `/health`)
- `locustfile.py` — load testing setup
- `docker-compose.yml` / `monitoring/prometheus.yml` — Prometheus + Grafana observability stack

## Stack
vLLM, AWQ (Marlin kernel), LoRA / PEFT, FastAPI, Locust, Prometheus, Grafana, Docker, PyTorch
