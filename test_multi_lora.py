"""
Sanity check: load the AWQ base model with vLLM and serve all 3 LoRA adapters
simultaneously via LoRARequest, confirming each produces distinct output.
"""

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL = "Qwen/Qwen2.5-3B-Instruct-AWQ"
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

ADAPTERS = {
    "sql": LoRARequest("sql-adapter", 1, "adapters/sql-adapter"),
    "summarize": LoRARequest("summarize-adapter", 2, "adapters/summarize-adapter"),
    "code": LoRARequest("code-adapter", 3, "adapters/code-adapter"),
}

TEST_PROMPTS = {
    "sql": "### Instruction:\nGiven the context, write a SQL query to answer the question.\n\n### Context:\nCREATE TABLE employees (id INT, name TEXT, department TEXT, salary INT)\n\n### Question:\nWhat is the average salary in the engineering department?\n\n### SQL:\n",
    "summarize": "### Instruction:\nSummarize the following dialogue.\n\n### Dialogue:\nA: Are we still on for lunch tomorrow?\nB: Yes! Noon at the usual place?\nA: Perfect, see you then.\n\n### Summary:\n",
    "code": "### Instruction:\nWrite a function that checks if a number is prime.\n\n### Response:\n",
}


def main():
    print("Loading AWQ base model with multi-LoRA support...")
    llm = LLM(
        model=MODEL,
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
        quantization="awq_marlin",
        enable_lora=True,
        max_loras=3,
        max_lora_rank=8,
    )
    print("Model loaded.\n")

    sampling_params = SamplingParams(temperature=0.0, max_tokens=80)

    for task, prompt in TEST_PROMPTS.items():
        print(f"=== {task} (via {task}-adapter) ===")
        outputs = llm.generate(
            [prompt],
            sampling_params,
            lora_request=ADAPTERS[task],
            use_tqdm=False,
        )
        print(outputs[0].outputs[0].text.strip())
        print()


if __name__ == "__main__":
    main()
