"""Stage 0: summarize LLM target/predicate extraction quality.

Pure local analysis; no LLM, no PLM.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def span_stats(values: List[int]) -> Dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": min(values),
        "max": max(values),
    }


def safe_md(s: Any, limit: int = 100) -> str:
    if s is None:
        return ""
    text = str(s).replace("|", "\\|").replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=Path, default=Path("results/diag/samples.jsonl"))
    p.add_argument("--extractions", type=Path, default=Path("results/diag/extractions.jsonl"))
    p.add_argument("--out_dir", type=Path, default=Path("results/diag"))
    p.add_argument("--examples", type=int, default=12)
    args = p.parse_args()

    samples = {r["id"]: r for r in read_jsonl(args.samples)}
    extractions = read_jsonl(args.extractions)
    by_id = {r["id"]: r for r in extractions if r.get("id") in samples}
    rows = list(by_id.values())

    if not rows:
        raise SystemExit("no matching extraction rows")

    both = [r for r in rows if r.get("target") and r.get("predicate")]
    target_ok = [r for r in rows if r.get("target")]
    pred_ok = [r for r in rows if r.get("predicate")]
    parse_ok = [r for r in rows if r.get("parse_ok")]
    target_in = [r for r in target_ok if r["target"] in r.get("text", "")]
    pred_in = [r for r in pred_ok if r["predicate"] in r.get("text", "")]
    both_in = [r for r in both if r["target"] in r.get("text", "") and r["predicate"] in r.get("text", "")]

    by_label: Dict[int, Dict[str, int]] = defaultdict(lambda: {"n": 0, "both": 0, "target": 0, "pred": 0})
    by_topic: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "both": 0})
    for r in rows:
        label = int(r.get("label", 0))
        by_label[label]["n"] += 1
        by_label[label]["both"] += int(bool(r.get("target") and r.get("predicate")))
        by_label[label]["target"] += int(bool(r.get("target")))
        by_label[label]["pred"] += int(bool(r.get("predicate")))
        topic = str(r.get("topic", "na"))
        by_topic[topic]["n"] += 1
        by_topic[topic]["both"] += int(bool(r.get("target") and r.get("predicate")))

    summary = {
        "n_samples": len(samples),
        "n_extractions": len(extractions),
        "n_matched": len(rows),
        "parse_ok_rate": rate(len(parse_ok), len(rows)),
        "target_rate": rate(len(target_ok), len(rows)),
        "predicate_rate": rate(len(pred_ok), len(rows)),
        "both_rate": rate(len(both), len(rows)),
        "target_in_text_rate": rate(len(target_in), len(target_ok)),
        "predicate_in_text_rate": rate(len(pred_in), len(pred_ok)),
        "both_in_text_rate": rate(len(both_in), len(both)),
        "target_len": span_stats([len(r["target"]) for r in target_ok]),
        "predicate_len": span_stats([len(r["predicate"]) for r in pred_ok]),
        "by_label": {
            str(k): {
                "n": v["n"],
                "both_rate": rate(v["both"], v["n"]),
                "target_rate": rate(v["target"], v["n"]),
                "predicate_rate": rate(v["pred"], v["n"]),
            }
            for k, v in sorted(by_label.items())
        },
        "by_topic": {
            k: {"n": v["n"], "both_rate": rate(v["both"], v["n"])} for k, v in sorted(by_topic.items())
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "extract_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "# Stage 0 extraction examples",
        "",
        f"matched={len(rows)} parse_ok={summary['parse_ok_rate']:.3f} "
        f"target={summary['target_rate']:.3f} predicate={summary['predicate_rate']:.3f} both={summary['both_rate']:.3f}",
        "",
        "| id | label | topic | text | target | predicate |",
        "|---:|---:|---|---|---|---|",
    ]
    for r in both[: args.examples]:
        lines.append(
            f"| {r['id']} | {r.get('label')} | {safe_md(r.get('topic'), 20)} | "
            f"{safe_md(r.get('text'), 90)} | {safe_md(r.get('target'), 40)} | {safe_md(r.get('predicate'), 40)} |"
        )
    (args.out_dir / "extract_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"examples: {args.out_dir / 'extract_examples.md'}")


if __name__ == "__main__":
    main()
