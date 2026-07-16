#!/usr/bin/env python3
"""Create a sidecar JSONL whose `answer` field uses the last <answer> tag."""

import argparse
import json
import re
from pathlib import Path


THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
STRICT_ANSWER_TWICE_PATTERN = re.compile(
    r"^\s*<answer>(.*?)</answer>\s*<think>(?=[\s\S]*?\S)[\s\S]*?</think>\s*<answer>(.*?)</answer>\s*$",
    re.DOTALL | re.IGNORECASE,
)


def extract_last_answer_fields(record):
    raw_response = record.get("raw_response", "") or ""
    think_match = THINK_PATTERN.search(raw_response)
    answers = ANSWER_PATTERN.findall(raw_response)
    valid = bool(STRICT_ANSWER_TWICE_PATTERN.match(raw_response))

    original_answer = (record.get("answer", "") or "").strip()
    last_answer = answers[-1].strip() if answers else original_answer
    think = think_match.group(1).strip() if think_match else (record.get("think", "") or "").strip()

    updated = dict(record)
    updated["think"] = think
    updated["answer"] = last_answer
    updated["has_valid_format"] = valid
    return updated, bool(answers and len(answers) >= 2 and last_answer != original_answer)


def build_default_output_path(input_path: Path) -> Path:
    if input_path.suffix:
        return input_path.with_name(f"{input_path.stem}-last-answer{input_path.suffix}")
    return input_path.with_name(f"{input_path.name}-last-answer")


def main():
    parser = argparse.ArgumentParser(description="Rewrite MERBench JSONL to use the last <answer> block.")
    parser.add_argument("input_file", help="Path to the original JSONL predictions.")
    parser.add_argument(
        "--output-file",
        default=None,
        help="Path to the rewritten JSONL. Defaults to <input>-last-answer.jsonl",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = Path(args.output_file) if args.output_file else build_default_output_path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    total = 0
    changed = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            total += 1
            record = json.loads(line)
            updated, did_change = extract_last_answer_fields(record)
            if did_change:
                changed += 1
            dst.write(json.dumps(updated, ensure_ascii=False) + "\n")

    print(f"Prepared last-answer JSONL: {output_path}")
    print(f"Processed {total} records; changed {changed} rows with answer-twice outputs.")


if __name__ == "__main__":
    main()
