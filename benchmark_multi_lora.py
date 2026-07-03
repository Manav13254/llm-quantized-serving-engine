"""
Benchmarks AWQ + multi-LoRA throughput/latency, mirroring benchmark_awq.py
for direct comparison against the no-LoRA AWQ baseline.
"""

import time
import csv
import json
import subprocess
from datetime import datetime

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL = "Qwen/Qwen2.5-3B-Instruct-AWQ"
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85
CONCURRENCY_LEVELS = [1, 2, 4, 8]
MAX_NEW_TOKENS = 200
OUTPUT_CSV = "results_multi_lora.csv"

SQL_PROMPT = "### Instruction:\nGiven the context, write a SQL query to answer the question.\n\n### Question:\nWhat is the average salary in the engineering department?\n\n### SQL:\n"

LORA_REQUEST = LoRARequest("sql-adapter", 1, "adapters/sql-adapter")


def get_gpu_memory_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        return int(out.decode().strip().split("\n")[0])
    except Exception:
        return -1


def run_batch(llm, prompts, max_tokens, use_lora):
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens, min_tokens=max_tokens, repetition_penalty=1.2)
    start = time.perf_counter()
    if use_lora:
        outputs = llm.generate(prompts, sampling_params, lora_request=LORA_REQUEST, use_tqdm=False)
    else:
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


def main():
    print(f"Loading {MODEL} with multi-LoRA enabled...")
    llm = LLM(
        model=MODEL,
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
        quantization="awq_marlin",
        enable_lora=True,
        max_loras=3,
        max_lora_rank=8,
    )
    print("Model loaded. Starting benchmark sweep.\n")

    rows = []

    for use_lora, config_label in [(False, "awq_lora_enabled_no_adapter"), (True, "awq_with_sql_adapter")]:
        for concurrency in CONCURRENCY_LEVELS:
            print(f"--- config={config_label}, concurrency={concurrency} ---")
            prompts = [SQL_PROMPT] * concurrency

            result = run_batch(llm, prompts, MAX_NEW_TOKENS, use_lora)
            mem = get_gpu_memory_mb()

            row = {
                "timestamp": datetime.now().isoformat(),
                "config": config_label,
                "concurrency": concurrency,
                "throughput_tok_s": result["throughput_tok_s"],
                "wall_time_s": result["wall_time_s"],
                "total_output_tokens": result["total_output_tokens"],
                "gpu_mem_used_mb": mem,
            }
            rows.append(row)
            print(json.dumps(row, indent=2))
            print()

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. Results written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
