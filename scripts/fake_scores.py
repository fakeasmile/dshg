"""Generate synthetic scores so analyze.py can be smoke-tested without a GPU.

This is NOT a scientific result. It creates a positive M for gold candidates
and a near-null M for non-gold candidates, then writes scores.jsonl with the
same schema as score_vllm.py.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SMOKE_DIR, read_jsonl, write_jsonl  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=SMOKE_DIR)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    candidates = read_jsonl(args.out_dir / "candidates.jsonl")
    views = read_jsonl(args.out_dir / "views.jsonl")
    gold = {(int(c["doc_id"]), int(c["cid"]), int(c["span_id"])): bool(c["gold"]) for c in candidates}
    rng = random.Random(args.seed)

    rows = []
    base_by_key = {}
    for v in views:
        key = (int(v["doc_id"]), int(v["cid"]), int(v["span_id"]))
        variant = v["variant"]
        if key not in base_by_key:
            base_by_key[key] = 0.25 + 0.25 * rng.random()
        base = base_by_key[key]
        if variant.startswith("s"):
            if gold.get(key):
                m3 = base - 0.25 - 0.03 * rng.random()
            else:
                m3 = base - 0.05 - 0.01 * rng.random()
        else:
            m3 = base - 0.05 - 0.01 * rng.random()
        m3 = max(0.01, min(0.99, m3))
        rows.append(
            {
                "view_id": v["view_id"],
                "doc_id": v["doc_id"],
                "cid": v["cid"],
                "span_id": v["span_id"],
                "variant": variant,
                "p1": 0.2,
                "p2": 0.3,
                "p3": m3,
                "m3": m3,
            }
        )
    write_jsonl(args.out_dir / "scores_fake.jsonl", rows)
    print(f"wrote {len(rows)} fake scores to {args.out_dir / 'scores_fake.jsonl'}")


if __name__ == "__main__":
    main()
