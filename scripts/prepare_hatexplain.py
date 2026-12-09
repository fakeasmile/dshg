r"""Prepare HateXplain for the binding experiments.

Input (place under ``--data_dir``):
    dataset.json           list of posts with post_tokens / annotators / targets
    post_id_divisions.json {"train": [...], "val": [...], "test": [...]}

Output:
    data/raw/HateXplain/{train,val,test}.json   content / label / spans / rationale_frac
    data/raw/HateXplain/stats.json

Binary label: hatespeech or offensive -> 1, normal -> 0 (majority of annotators).
Evidence spans: token positions where at least 2 of 3 annotators marked a
rationale, merged into character spans.

Run:
    python scripts\prepare_hatexplain.py --data_dir D:\data\HateXplain
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORKSPACE = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "data" / "raw" / "HateXplain")
    return p.parse_args()


def token_offsets(tokens: List[str]) -> Tuple[str, List[Tuple[int, int]]]:
    text = " ".join(tokens)
    offsets: List[Tuple[int, int]] = []
    pos = 0
    for t in tokens:
        offsets.append((pos, pos + len(t)))
        pos += len(t) + 1
    return text, offsets


def majority_label(annotators: List[Dict[str, Any]]) -> int:
    labels = [str(a.get("label", "")).lower() for a in annotators]
    counts = Counter(labels)
    top = counts.most_common(1)[0][0]
    return 1 if top in {"hatespeech", "offensive"} else 0


def rationale_spans(tokens: List[str], offsets: List[Tuple[int, int]], annotators: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    n = len(tokens)
    votes = [0] * n
    for a in annotators:
        rat = a.get("rationales") or []
        for i in range(min(n, len(rat))):
            votes[i] += int(bool(rat[i]))
    keep = [v >= 2 for v in votes]
    spans: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and keep[j + 1]:
            j += 1
        spans.append((offsets[i][0], offsets[j][1]))
        i = j + 1
    return spans


def main() -> None:
    args = parse_args()
    data_dir: Path = args.data_dir
    posts = json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))
    divisions = json.loads((data_dir / "post_id_divisions.json").read_text(encoding="utf-8"))
    if isinstance(posts, dict):
        posts = list(posts.values())

    by_id = {}
    for rec in posts:
        by_id[str(rec.get("post_id"))] = rec

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Any] = {}
    for split in ["train", "val", "test"]:
        rows = []
        for pid in divisions.get(split, []):
            rec = by_id.get(str(pid))
            if rec is None:
                continue
            tokens = [str(t) for t in rec.get("post_tokens", [])]
            if not tokens:
                continue
            text, offsets = token_offsets(tokens)
            annotators = rec.get("annotators", [])
            label = majority_label(annotators)
            spans = rationale_spans(tokens, offsets, annotators)
            rows.append(
                {
                    "id": str(pid),
                    "content": text,
                    "label": label,
                    "spans": spans,
                    "n_tokens": len(tokens),
                    "rationale_frac": sum(e - s for s, e in spans) / max(1, len(text)),
                    "targets": rec.get("targets", []),
                }
            )
        (args.out_dir / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        stats[split] = {
            "n": len(rows),
            "pos_rate": sum(r["label"] for r in rows) / max(1, len(rows)),
            "with_spans": sum(1 for r in rows if r["spans"]),
            "mean_rationale_frac": sum(r["rationale_frac"] for r in rows) / max(1, len(rows)),
        }
        print(split, stats[split], flush=True)

    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
