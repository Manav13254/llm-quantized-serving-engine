"""
Generates outputs from one model for a fixed eval prompt set.
Run once per model (FP16, then AWQ) - saves to JSON for later comparison.

Usage:
    python generate_eval_outputs.py fp16
    python generate_eval_outputs.py awq
"""

import sys
import json
from vllm import LLM, SamplingParams

CONFIGS = {
    "fp16": {"model": "Qwen/Qwen2.5-3B-Instruct", "quantization": None},
    "awq": {"model": "Qwen/Qwen2.5-3B-Instruct-AWQ", "quantization": "awq_marlin"},
}

# Mix of categories: factual QA (checkable), reasoning, summarization, instruction-following
EVAL_PROMPTS = [
    {"id": "qa1", "category": "factual_qa", "prompt": "What is the capital of France? Answer in one word.", "expected_keywords": ["paris"]},
    {"id": "qa2", "category": "factual_qa", "prompt": "Who wrote the play Romeo and Juliet? Answer in one line.", "expected_keywords": ["shakespeare"]},
    {"id": "qa3", "category": "factual_qa", "prompt": "What is the chemical symbol for gold? Answer in one word.", "expected_keywords": ["au"]},
    {"id": "qa4", "category": "factual_qa", "prompt": "In what year did World War II end? Answer with just the year.", "expected_keywords": ["1945"]},
    {"id": "qa5", "category": "factual_qa", "prompt": "What is the largest planet in our solar system? Answer in one word.", "expected_keywords": ["jupiter"]},
    {"id": "math1", "category": "reasoning", "prompt": "If a train travels 60 miles in 1.5 hours, what is its average speed in mph? Show your reasoning briefly.", "expected_keywords": ["40"]},
    {"id": "math2", "category": "reasoning", "prompt": "What is 17 multiplied by 23? Just give the number.", "expected_keywords": ["391"]},
    {"id": "reason1", "category": "reasoning", "prompt": "If all cats are mammals, and all mammals are animals, are all cats animals? Answer yes or no with a one-sentence reason.", "expected_keywords": ["yes"]},
    {"id": "sum1", "category": "summarization", "prompt": "Summarize in one sentence: The industrial revolution began in Britain in the late 18th century and transformed manufacturing through mechanization, leading to urbanization and significant social change.", "expected_keywords": []},
    {"id": "sum2", "category": "summarization", "prompt": "Summarize in one sentence: Photosynthesis is the process by which plants convert light energy into chemical energy, using carbon dioxide and water to produce glucose and oxygen.", "expected_keywords": []},
    {"id": "code1", "category": "coding", "prompt": "Write a Python function that returns the factorial of a number using recursion.", "expected_keywords": ["def", "return"]},
    {"id": "code2", "category": "coding", "prompt": "Write a SQL query to select all rows from a table called 'users' where age is greater than 18.", "expected_keywords": ["select", "users", "18"]},
    {"id": "inst1", "category": "instruction_following", "prompt": "List exactly 3 primary colors, one per line, no extra text.", "expected_keywords": ["red", "blue", "yellow"]},
    {"id": "inst2", "category": "instruction_following", "prompt": "Translate 'Good morning' into French. Just give the translation.", "expected_keywords": ["bonjour"]},
    {"id": "open1", "category": "open_ended", "prompt": "Give one practical tip for staying focused while studying.", "expected_keywords": []},
]


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in CONFIGS:
        print("Usage: python generate_eval_outputs.py [fp16|awq]")
        sys.exit(1)

    config_name = sys.argv[1]
    config = CONFIGS[config_name]

    print(f"Loading {config_name}: {config['model']}")
    kwargs = {"model": config["model"], "gpu_memory_utilization": 0.85, "max_model_len": 4096}
    if config["quantization"]:
        kwargs["quantization"] = config["quantization"]

    llm = LLM(**kwargs)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=200)

    prompts = [p["prompt"] for p in EVAL_PROMPTS]
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)

    results = []
    for item, output in zip(EVAL_PROMPTS, outputs):
        generated_text = output.outputs[0].text.strip()
        results.append({
            "id": item["id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "expected_keywords": item["expected_keywords"],
            "output": generated_text,
        })

    out_file = f"eval_outputs_{config_name}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} outputs to {out_file}")


if __name__ == "__main__":
    main()
