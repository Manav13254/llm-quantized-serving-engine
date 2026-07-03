"""
Trains a single LoRA adapter on a small instruction dataset, using QLoRA
(4-bit quantized base model) to keep memory usage low on a 6GB GPU.

Usage:
    python train_lora.py sql
    python train_lora.py summarize
    python train_lora.py code
"""

import sys
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_EXAMPLES = 300  # keep training fast; specialization shows up quickly

TASK_CONFIGS = {
    "sql": {
        "dataset": "b-mc2/sql-create-context",
        "output_dir": "adapters/sql-adapter",
        "format_fn": lambda ex: (
            f"### Instruction:\nGiven the context, write a SQL query to answer the question.\n\n"
            f"### Context:\n{ex['context']}\n\n### Question:\n{ex['question']}\n\n"
            f"### SQL:\n{ex['answer']}"
        ),
    },
    "summarize": {
        "dataset": "knkarthick/samsum",
        "output_dir": "adapters/summarize-adapter",
        "format_fn": lambda ex: (
            f"### Instruction:\nSummarize the following dialogue.\n\n"
            f"### Dialogue:\n{ex['dialogue']}\n\n### Summary:\n{ex['summary']}"
        ),
    },
    "code": {
        "dataset": "iamtarun/python_code_instructions_18k_alpaca",
        "output_dir": "adapters/code-adapter",
        "format_fn": lambda ex: (
            f"### Instruction:\n{ex['instruction']}\n\n"
            f"### Response:\n{ex['output']}"
        ),
    },
}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in TASK_CONFIGS:
        print(f"Usage: python train_lora.py [{'|'.join(TASK_CONFIGS.keys())}]")
        sys.exit(1)

    task = sys.argv[1]
    config = TASK_CONFIGS[task]

    print(f"=== Training LoRA adapter for task: {task} ===")
    print(f"Dataset: {config['dataset']}")

    # Load dataset
    dataset = load_dataset(config["dataset"], split="train")
    if len(dataset) > MAX_EXAMPLES:
        dataset = dataset.shuffle(seed=42).select(range(MAX_EXAMPLES))
    print(f"Using {len(dataset)} examples")

    # Format into single text field
    def format_example(ex):
        return {"text": config["format_fn"](ex)}

    dataset = dataset.map(format_example, remove_columns=dataset.column_names)

    # 4-bit quantized base model for QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA config: rank 8, targeting attention Q/V projections
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=config["output_dir"],
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )

    trainer.train()

    # Save just the adapter (small, a few MB)
    model.save_pretrained(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    print(f"Adapter saved to {config['output_dir']}")


if __name__ == "__main__":
    main()
