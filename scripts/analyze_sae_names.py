"""MIS-CBM Step 2c: summarize SAE feature names and top snippets.

Pure local analysis; no LLM, no PLM.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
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


def safe(s: Any, n: int = 100) -> str:
    if s is None:
        return ""
    return str(s).replace("|", "\\|").replace("\n", " ")[:n]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--names", type=Path, default=Path("results/sae_tops/names.jsonl"))
    p.add_argument("--tops", type=Path, default=Path("results/sae_tops/top_activations.json"))
    p.add_argument("--out_dir", type=Path, default=Path("results/sae_tops"))
    p.add_argument("--examples", type=int, default=30)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = read_jsonl(args.names)
    tops: Dict[str, List[Dict[str, Any]]] = json.loads(args.tops.read_text(encoding="utf-8"))
    ok = [r for r in names if r.get("name")]
    counts = Counter(str(r["name"]).strip() for r in ok)
    lengths = [len(str(r["name"]).strip()) for r in ok]

    summary = {
        "n": len(names),
        "parse_ok": len(ok),
        "parse_ok_rate": len(ok) / len(names) if names else 0.0,
        "unique_names": len(counts),
        "duplicate_names": {k: v for k, v in counts.items() if v > 1},
        "name_len_mean": round(statistics.mean(lengths), 2) if lengths else 0.0,
        "name_len_median": round(statistics.median(lengths), 2) if lengths else 0.0,
    }
    (args.out_dir / "names_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# SAE feature names",
        "",
        f"n={summary['n']} parse_ok={summary['parse_ok_rate']:.3f} unique={summary['unique_names']}",
        "",
        "| feature | name | top snippet |",
        "|---|---|---|",
    ]
    for r in ok[: args.examples]:
        fid = str(r["feature_id"])
        snippet = ""
        if tops.get(fid):
            snippet = tops[fid][0].get("snippet") or tops[fid][0].get("text") or ""
        lines.append(f"| {fid} | {safe(r['name'], 40)} | {safe(snippet, 120)} |")
    (args.out_dir / "names_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
