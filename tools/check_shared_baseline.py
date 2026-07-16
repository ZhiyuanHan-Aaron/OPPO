#!/usr/bin/env python3
"""Compare shared files between the OPPO and MER-R1 project trees."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


METHOD_FILES = {
    ".gitattributes",
    ".gitignore",
    "README.md",
    "affect_r1/affect_reward.py",
    "affect_r1/build_rubric_embeddings.py",
    "affect_r1/data/rl_rubric_embeddings.pt",
    "affect_r1/papo_utils.py",
    "affect_r1/submit_grpo_gdpo.sh",
    "affect_r1/submit_grpo_papo.sh",
    "src/open-r1-multimodal/src/open_r1/grpo_qwenomni.py",
    "src/open-r1-multimodal/src/open_r1/trainer/grpo_trainer.py",
    "tools/rebase_rubric_embeddings.py",
}
METHOD_PREFIXES = ("affect_r1/logit_reward/",)
IGNORED_PREFIXES = (".git/", "outputs/", "output/", "wandb/", "__pycache__/")


def is_shared(relative: str) -> bool:
    if relative in METHOD_FILES:
        return False
    if relative.endswith((".pyc", ".log")):
        return False
    return not relative.startswith(METHOD_PREFIXES + IGNORED_PREFIXES)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def manifest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): digest(path)
        for path in root.rglob("*")
        if path.is_file() and is_shared(path.relative_to(root).as_posix())
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("other", type=Path, help="Path to the sibling project")
    args = parser.parse_args()

    here = Path(__file__).resolve().parents[1]
    other = args.other.expanduser().resolve()
    if not other.is_dir():
        parser.error(f"not a project directory: {other}")

    left, right = manifest(here), manifest(other)
    failures = []
    for name in sorted(left.keys() | right.keys()):
        if name not in left:
            failures.append(f"only in {other.name}: {name}")
        elif name not in right:
            failures.append(f"only in {here.name}: {name}")
        elif left[name] != right[name]:
            failures.append(f"content differs: {name}")

    if failures:
        print("Shared baseline mismatch:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print(f"Shared baseline OK: {len(left)} identical files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
