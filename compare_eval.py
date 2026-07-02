"""
Compares FP16 vs AWQ outputs on the eval set.
Auto-scores keyword-checkable prompts, prints side-by-side for open-ended ones.
"""

import json

with open("eval_outputs_fp16.json") as f:
    fp16_results = {item["id"]: item for item in json.load(f)}

with open("eval_outputs_awq.json") as f:
    awq_results = {item["id"]: item for item in json.load(f)}


def keyword_match(output_text, keywords):
    if not keywords:
        return None  # not auto-scorable
    text_lower = output_text.lower()
    return all(kw.lower() in text_lower for kw in keywords)


def main():
    scorable_total = 0
    fp16_correct = 0
    awq_correct = 0

    print("=" * 80)
    for item_id, fp16_item in fp16_results.items():
        awq_item = awq_results[item_id]
        keywords = fp16_item["expected_keywords"]

        print(f"\n[{item_id}] ({fp16_item['category']})")
        print(f"Prompt: {fp16_item['prompt']}")
        print(f"\n  FP16: {fp16_item['output'][:300]}")
        print(f"\n  AWQ:  {awq_item['output'][:300]}")

        if keywords:
            scorable_total += 1
            fp16_ok = keyword_match(fp16_item["output"], keywords)
            awq_ok = keyword_match(awq_item["output"], keywords)
            fp16_correct += int(fp16_ok)
            awq_correct += int(awq_ok)
            print(f"\n  Auto-score -> FP16: {'PASS' if fp16_ok else 'FAIL'} | AWQ: {'PASS' if awq_ok else 'FAIL'}")
        else:
            print("\n  (open-ended - eyeball this one yourself)")

        print("-" * 80)

    print("\n" + "=" * 80)
    print(f"AUTO-SCORABLE SUMMARY ({scorable_total} prompts with keyword checks)")
    print(f"  FP16: {fp16_correct}/{scorable_total}")
    print(f"  AWQ:  {awq_correct}/{scorable_total}")
    print("=" * 80)


if __name__ == "__main__":
    main()
