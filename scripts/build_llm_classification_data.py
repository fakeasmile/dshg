r"""Build TOXICN train/val data for a standalone Qwen3 classifier."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/TOXICN/test.json"))
    p.add_argument("--out_dir", type=Path, default=Path("data/llm_classification"))
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def split(rows: List[Dict[str, Any]], ratio: float, seed: int):
    rng = random.Random(seed)
    by = {0: [], 1: []}
    for r in rows:
        by[int(r["toxic"])].append(r)
    train, val = [], []
    for y, items in by.items():
        rng.shuffle(items)
        n = max(1, int(round(len(items) * ratio)))
        val.extend(items[:n])
        train.extend(items[n:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main() -> None:
    args = parse_args()
    rows = json.loads(args.train.read_text(encoding="utf-8"))
    train, val = split(rows, args.val_ratio, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train), ("val", val)]:
        with open(args.out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps({"text": str(r["content"]), "label": int(r["toxic"])}, ensure_ascii=False) + "\n")
    if args.test.exists():
        test_rows = json.loads(args.test.read_text(encoding="utf-8"))
        with open(args.out_dir / "test.jsonl", "w", encoding="utf-8") as f:
            for r in test_rows:
                f.write(json.dumps({"text": str(r["content"]), "label": int(r["toxic"])}, ensure_ascii=False) + "\n")
    print(f"train={len(train)} val={len(val)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
