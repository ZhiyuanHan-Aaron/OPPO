#!/usr/bin/env python3
"""Rewrite media-path keys in a PAPO rubric embedding database."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--old-root", required=True)
    parser.add_argument("--new-root", required=True)
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must differ; inspect the rewritten file before replacing the original")

    database = torch.load(args.input, map_location="cpu", weights_only=False)
    if not isinstance(database, dict):
        raise TypeError("Expected a dictionary keyed by media path")

    rewritten = {}
    changed = 0
    old_root = args.old_root.rstrip("/")
    new_root = args.new_root.rstrip("/")
    for key, value in database.items():
        new_key = new_root + key[len(old_root) :] if isinstance(key, str) and key.startswith(old_root) else key
        if new_key in rewritten:
            raise ValueError(f"Path rewrite collision: {new_key}")
        rewritten[new_key] = value
        changed += int(new_key != key)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rewritten, args.output)
    print(f"Wrote {len(rewritten)} entries to {args.output}; changed {changed} keys")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
