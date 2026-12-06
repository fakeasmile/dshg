"""Validate build_pilot outputs: span lengths, controls, donors, variant texts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PILOT_DIR, overlaps, read_jsonl  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=PILOT_DIR)
    args = p.parse_args()

    docs = {int(d["doc_id"]): d for d in read_jsonl(args.out_dir / "docs.jsonl")}
    candidates = read_jsonl(args.out_dir / "candidates.jsonl")
    views = read_jsonl(args.out_dir / "views.jsonl")

    view_map: Dict[tuple, Dict[str, str]] = {}
    for v in views:
        key = (int(v["doc_id"]), int(v["cid"]), int(v["span_id"]))
        view_map.setdefault(key, {})[v["variant"]] = v["content"]

    errors: List[str] = []
    gold_controls = 0
    for row in candidates:
        doc = docs[int(row["doc_id"])]
        content = doc["content"]
        start, end = int(row["start"]), int(row["end"])
        length = end - start
        donors = row["donors"]
        control = row["control"]
        if len(donors) != 2:
            errors.append(f"donors != 2: {row}")
        for d in donors:
            if len(d) != length:
                errors.append(f"donor len {len(d)} != {length}: {row}")
        cstart, cend = int(control["start"]), int(control["end"])
        if cend - cstart != length:
            errors.append(f"control len != {length}: {row}")
        if overlaps((start, end), (cstart, cend)):
            errors.append(f"candidate overlaps control: {row}")
        gold = [tuple(x) for x in doc["gold_spans"]]
        if any(overlaps((cstart, cend), g) for g in gold):
            gold_controls += 1
            errors.append(f"control overlaps gold: {row}")

        key = (int(row["doc_id"]), int(row["cid"]), int(row["span_id"]))
        variants = view_map.get(key, {})
        expected = {
            "s_d1": content[:start] + donors[0] + content[end:],
            "s_d2": content[:start] + donors[1] + content[end:],
            "c_d1": content[:cstart] + donors[0] + content[cend:],
            "c_d2": content[:cstart] + donors[1] + content[cend:],
        }
        for variant, text in expected.items():
            if variants.get(variant) != text:
                errors.append(f"variant mismatch {key} {variant}")

    print(f"docs={len(docs)} candidates={len(candidates)} views={len(views)} unique_view_keys={len(view_map)}")
    print(f"views_per_candidate={len(views) / len(candidates):.2f}" if candidates else "no candidates")
    print(f"gold_controls={gold_controls}")
    if errors:
        print(f"ERRORS={len(errors)}")
        for e in errors[:10]:
            print("  ", e)
        raise SystemExit(1)
    print("VALIDATION_OK")

    # show one example
    if candidates:
        row = candidates[0]
        doc = docs[int(row["doc_id"])]
        print("\nexample:")
        print(json.dumps(
            {
                "doc_id": row["doc_id"],
                "content": doc["content"][:80],
                "gold_spans": doc["gold_spans"],
                "span": [row["start"], row["end"], row["span_text"]],
                "source": row["source"],
                "gold": row["gold"],
                "control": row["control"],
                "donors": row["donors"],
            },
            ensure_ascii=True,
            indent=2,
        ))


if __name__ == "__main__":
    main()
