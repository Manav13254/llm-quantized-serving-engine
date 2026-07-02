"""
Phase 1 benchmark: FP16 baseline for Qwen2.5-3B-Instruct on a 6GB GPU.
Sweeps concurrency and prompt length, logs throughput/TTFT/ITL/GPU memory to CSV.

Usage:
    python benchmark_fp16.py
"""

import time
import csv
import json
import subprocess
from datetime import datetime

from vllm import LLM, SamplingParams

# ---------------------------------------------------------------------------
# Config — adjust here, keep the rest of the script untouched
# ---------------------------------------------------------------------------
MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_MODEL_LEN = 4096          # locked in from Phase 0 testing
GPU_MEM_UTIL = 0.85
CONCURRENCY_LEVELS = [1, 2, 4]
MAX_NEW_TOKENS = 200
OUTPUT_CSV = "results_fp16.csv"

SHORT_PROMPT = "Explain what a hash map is in one paragraph."
LONG_PROMPT = (
    "Summarize the following in detail, covering causes, key events, and consequences: "
    + "The industrial revolution transformed manufacturing, transportation, and society. " * 40
)

PROMPT_SETS = {
    "short": SHORT_PROMPT,
    "long": LONG_PROMPT,
}


def get_gpu_memory_mb() -> int:
    """Query current GPU memory usage via nvidia-smi (works from inside WSL)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        return int(out.decode().strip().split("\n")[0])
    except Exception as e:
        return -1


def run_batch(llm: LLM, prompts: list[str], max_tokens: int) -> dict:
    """
    Run a batch of prompts concurrently through vLLM, return timing + token stats.
    vLLM's LLM.generate() natively batches all prompts passed in one call —
    this IS the concurrency mechanism (continuous batching under the hood).
    """
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    end = time.perf_counter()

    wall_time = end - start
    total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    throughput = total_output_tokens / wall_time if wall_time > 0 else 0

    return {
        "wall_time_s": round(wall_time, 3),
        "total_output_tokens": total_output_tokens,
        "throughput_tok_s": round(throughput, 2),
    }


def estimate_ttft(llm: LLM, prompts: list[str]) -> float:
    """
    Approximate Time-To-First-Token by running the same batch with max_tokens=1.
    This isolates prefill cost (the compute-bound phase) from decode.
    Not a true per-token stream measurement, but a solid proxy for comparison.
    """
    sampling_params = SamplingParams(temperature=0.0, max_tokens=1)
    start = time.perf_counter()
    llm.generate(prompts, sampling_params, use_tqdm=False)
    end = time.perf_counter()
    return round(end - start, 3)


def main():
    print(f"Loading model: {MODEL} (FP16, max_model_len={MAX_MODEL_LEN})")
    llm = LLM(
        model=MODEL,
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
    )
    print("Model loaded. Starting benchmark sweep.\n")

    rows = []

    for prompt_label, prompt_text in PROMPT_SETS.items():
        for concurrency in CONCURRENCY_LEVELS:
            print(f"--- prompt={prompt_label}, concurrency={concurrency} ---")

            prompts = [prompt_text] * concurrency

            mem_before = get_gpu_memory_mb()
            ttft = estimate_ttft(llm, prompts)
            batch_result = run_batch(llm, prompts, MAX_NEW_TOKENS)
            mem_after = get_gpu_memory_mb()

            # inter-token latency approx: (total wall time - ttft) / tokens per request
            tokens_per_request = batch_result["total_output_tokens"] / concurrency
            decode_time = max(batch_result["wall_time_s"] - ttft, 0.001)
            itl = decode_time / max(tokens_per_request - 1, 1)

            row = {
                "timestamp": datetime.now().isoformat(),
                "config": "fp16",
                "prompt_type": prompt_label,
                "concurrency": concurrency,
                "ttft_s": ttft,
                "itl_s_per_token": round(itl, 4),
                "throughput_tok_s": batch_result["throughput_tok_s"],
                "wall_time_s": batch_result["wall_time_s"],
                "total_output_tokens": batch_result["total_output_tokens"],
                "gpu_mem_used_mb": mem_after,
            }
            rows.append(row)
            print(json.dumps(row, indent=2))
            print()

    # write CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. Results written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
