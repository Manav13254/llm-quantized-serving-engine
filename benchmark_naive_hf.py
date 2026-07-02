"""
Naive baseline: plain HuggingFace transformers.generate() - no vLLM.
Same model, same prompts, same concurrency levels as benchmark_fp16.py,
for a direct "why does vLLM matter" comparison.

Note: transformers.generate() doesn't do continuous batching the way vLLM does -
concurrency here just means "N sequential calls" unless we manually batch the
tokenizer inputs. We do true batched generation (padding) to keep it a fair-ish
comparison of batched throughput, not artificially crippled.
"""

import time
import csv
import json
import subprocess
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-3B-Instruct"
CONCURRENCY_LEVELS = [1, 2, 4]
MAX_NEW_TOKENS = 200
OUTPUT_CSV = "results_naive_hf.csv"

SHORT_PROMPT = "Explain what a hash map is in one paragraph."
LONG_PROMPT = (
    "Summarize the following in detail, covering causes, key events, and consequences: "
    + "The industrial revolution transformed manufacturing, transportation, and society. " * 40
)

PROMPT_SETS = {"short": SHORT_PROMPT, "long": LONG_PROMPT}


def get_gpu_memory_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        return int(out.decode().strip().split("\n")[0])
    except Exception:
        return -1


def run_batch(model, tokenizer, prompts, max_new_tokens):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    end = time.perf_counter()

    wall_time = end - start
    # count only newly generated tokens, not the padded input
    new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
    total_output_tokens = int((new_tokens != tokenizer.pad_token_id).sum().item())
    throughput = total_output_tokens / wall_time if wall_time > 0 else 0

    return {
        "wall_time_s": round(wall_time, 3),
        "total_output_tokens": total_output_tokens,
        "throughput_tok_s": round(throughput, 2),
    }


def main():
    print(f"Loading {MODEL} via plain transformers (no vLLM)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for correct generation with padding

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()
    print("Model loaded. Starting benchmark sweep.\n")

    rows = []

    for prompt_label, prompt_text in PROMPT_SETS.items():
        for concurrency in CONCURRENCY_LEVELS:
            print(f"--- prompt={prompt_label}, concurrency={concurrency} ---")
            prompts = [prompt_text] * concurrency

            try:
                result = run_batch(model, tokenizer, prompts, MAX_NEW_TOKENS)
                mem = get_gpu_memory_mb()
                row = {
                    "timestamp": datetime.now().isoformat(),
                    "config": "naive_hf",
                    "prompt_type": prompt_label,
                    "concurrency": concurrency,
                    "throughput_tok_s": result["throughput_tok_s"],
                    "wall_time_s": result["wall_time_s"],
                    "total_output_tokens": result["total_output_tokens"],
                    "gpu_mem_used_mb": mem,
                    "status": "ok",
                }
            except torch.cuda.OutOfMemoryError:
                row = {
                    "timestamp": datetime.now().isoformat(),
                    "config": "naive_hf",
                    "prompt_type": prompt_label,
                    "concurrency": concurrency,
                    "throughput_tok_s": None,
                    "wall_time_s": None,
                    "total_output_tokens": None,
                    "gpu_mem_used_mb": get_gpu_memory_mb(),
                    "status": "OOM",
                }
                torch.cuda.empty_cache()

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
