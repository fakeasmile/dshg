r"""Evaluate LLM concept-extraction output against STATE gold quadruples.

Input:
  --gold   data/llm_extraction/test.jsonl  (has text + gold.targets)
  --pred   results/.../state_test_pred.jsonl (has id/text/pred)

Metrics: JSON parse rate, char-level span P/R/F1, group/hateful accuracy,
quad-set exact match.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_substring_spans, merge_spans  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--gold", type=Path, default=Path("data/llm_extraction/test.jsonl"))
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/llm_extraction/eval.json"))
    return p.parse_args()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def masks_from_quads(text: str, quads: List[Dict[str, Any]]) -> Tuple[List[int], set, set]:
    spans = []
    groups, hates = set(), set()
    for q in quads or []:
        if not isinstance(q, dict):
            continue
        for key in ("target", "argument"):
            v = q.get(key)
            if isinstance(v, str) and v.strip():
                spans.extend(find_substring_spans(text, v.strip()))
        g = q.get("group")
        h = q.get("hateful")
        if isinstance(g, str):
            groups.add(g.strip())
        if isinstance(h, str):
            hates.add(h.strip())
    merged = merge_spans(spans)
    mask = [0] * len(text)
    for a, b in merged:
        for i in range(max(0, a), min(len(text), b)):
            mask[i] = 1
    return mask, groups, hates


def main() -> None:
    args = parse_args()
    gold = {str(r["text"]): r for r in read_jsonl(args.gold)}
    pred = read_jsonl(args.pred)
    tp = fp = fn = 0
    parse_ok = 0
    group_hit = group_total = 0
    hate_hit = hate_total = 0
    exact = 0
    n = 0
    for r in pred:
        text = str(r.get("text", ""))
        g = gold.get(text)
        if g is None:
            continue
        n += 1
        p = r.get("pred")
        if isinstance(p, dict) and p.get("targets") is not None:
            parse_ok += 1
        else:
            p = {"targets": []}
        gm, gg, gh = masks_from_quads(text, g.get("gold", {}).get("targets", []))
        pm, pg, ph = masks_from_quads(text, p.get("targets", []))
        for a, b in zip(pm, gm):
            tp += int(a == 1 and b == 1)
            fp += int(a == 1 and b == 0)
            fn += int(a == 0 and b == 1)
        if pg:
            group_total += 1
            group_hit += int(bool(pg & gg))
        if ph:
            hate_total += 1
            hate_hit += int(bool(ph & gh))
        # exact quad-set match on (target, argument, group, hateful)
        def norm(qs):
            return Counter(
                (
                    str(q.get("target")),
                    str(q.get("argument")),
                    str(q.get("group")),
                    str(q.get("hateful")),
                )
                for q in qs
                if isinstance(q, dict)
            )

        exact += int(norm(g.get("gold", {}).get("targets", [])) == norm(p.get("targets", [])))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    out = {
        "n": n,
        "parse_rate": parse_ok / max(1, n),
        "span_precision": prec,
        "span_recall": rec,
        "span_f1": f1,
        "group_acc": group_hit / max(1, group_total),
        "hateful_acc": hate_hit / max(1, hate_total),
        "exact_quad_set": exact / max(1, n),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
