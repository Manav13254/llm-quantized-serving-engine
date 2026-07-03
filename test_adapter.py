"""
Quick sanity check: does a LoRA adapter actually change the model's output
compared to the base model, on a held-out example for its task?
"""

import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

TEST_PROMPTS = {
    "sql": "adapters/sql-adapter",
    "summarize": "adapters/summarize-adapter",
    "code": "adapters/code-adapter",
}

TEST_INPUT = {
    "sql": "### Instruction:\nGiven the context, write a SQL query to answer the question.\n\n### Context:\nCREATE TABLE employees (id INT, name TEXT, department TEXT, salary INT)\n\n### Question:\nWhat is the average salary in the engineering department?\n\n### SQL:\n",
    "summarize": "### Instruction:\nSummarize the following dialogue.\n\n### Dialogue:\nA: Are we still on for lunch tomorrow?\nB: Yes! Noon at the usual place?\nA: Perfect, see you then.\n\n### Summary:\n",
    "code": "### Instruction:\nWrite a function that checks if a number is prime.\n\n### Response:\n",
}


def generate(model, tokenizer, prompt, max_new_tokens=80):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "sql"
    adapter_path = TEST_PROMPTS[task]
    prompt = TEST_INPUT[task]

    print(f"Loading base model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")

    print("\n=== BASE MODEL OUTPUT ===")
    base_output = generate(base_model, tokenizer, prompt)
    print(base_output)

    print(f"\nLoading adapter: {adapter_path}")
    adapted_model = PeftModel.from_pretrained(base_model, adapter_path)

    print("\n=== ADAPTER OUTPUT ===")
    adapter_output = generate(adapted_model, tokenizer, prompt)
    print(adapter_output)


if __name__ == "__main__":
    main()
