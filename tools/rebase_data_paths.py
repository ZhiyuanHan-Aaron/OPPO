#!/usr/bin/env python3
"""Rewrite media-root prefixes in released JSON/JSONL training records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PATH_KEYS = {"path", "video", "audio_path", "image", "image_path", "video_path"}


def rewrite_paths(value: Any, old_root: str, new_root: str, key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {name: rewrite_paths(item, old_root, new_root, name) for name, item in value.items()}
    if isinstance(value, list):
        return [rewrite_paths(item, old_root, new_root, key) for item in value]
    if key in PATH_KEYS and isinstance(value, str) and value.startswith(old_root):
        return new_root.rstrip("/") + value[len(old_root.rstrip("/")) :]
    return value


def iter_records(path: Path):
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError("JSON input must contain a list of records")
        yield from payload
        return
    raise ValueError("Input must be .json or .jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--old-root", required=True)
    parser.add_argument("--new-root", required=True)
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must differ; inspect the rewritten file before replacing the original")

    records = [rewrite_paths(row, args.old_root, args.new_root) for row in iter_records(args.input)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        if args.output.suffix == ".jsonl":
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        elif args.output.suffix == ".json":
            json.dump(records, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        else:
            parser.error("output must be .json or .jsonl")
    print(f"Wrote {len(records)} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
