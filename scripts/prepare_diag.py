"""Stage 0: sample real documents for target/predicate extraction diagnostics.

No LLM, no PLM, no labels beyond the dataset's task label.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--out", type=Path, default=Path("results/diag/samples.jsonl"))
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data: List[Dict[str, Any]] = json.loads(args.data.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)

    groups: Dict[tuple, List[int]] = defaultdict(list)
    for i, rec in enumerate(data):
        groups[(rec.get("topic", "na"), int(rec.get("toxic", 0)))].append(i)

    quota = max(1, args.n // max(1, len(groups)))
    picked: List[int] = []
    seen = set()
    for key in sorted(groups):
        ids = groups[key][:]
        rng.shuffle(ids)
        for i in ids[:quota]:
            if i not in seen:
                picked.append(i)
                seen.add(i)

    if len(picked) < args.n:
        rest = [i for i in range(len(data)) if i not in seen]
        rng.shuffle(rest)
        picked.extend(rest[: args.n - len(picked)])
    picked = picked[: args.n]

    rows = []
    for i in picked:
        rec = data[i]
        text = rec.get("content", "")
        if not text:
            continue
        rows.append(
            {
                "id": i,
                "text": text,
                "label": int(rec.get("toxic", 0)),
                "topic": rec.get("topic", "na"),
                "platform": rec.get("platform", "na"),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"data={args.data} total={len(data)} sampled={len(rows)}")
    print("topic/label:", dict(Counter((r["topic"], r["label"]) for r in rows)))
    print(f"out={args.out}")


if __name__ == "__main__":
    main()
