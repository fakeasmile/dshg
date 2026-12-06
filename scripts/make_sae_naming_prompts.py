"""MIS-CBM Step 2a: build simple per-feature naming prompts.

One feature per prompt, top snippets only; no multi-task instructions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tops", type=Path, default=Path("results/sae_tops/top_activations.json"))
    p.add_argument("--out", type=Path, default=Path("results/sae_tops/naming_prompts.jsonl"))
    p.add_argument("--max_snippets", type=int, default=5)
    p.add_argument("--max_chars", type=int, default=180)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tops: Dict[str, List[Dict[str, Any]]] = json.loads(args.tops.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for fid, items in tops.items():
            snippets = []
            for it in items[: args.max_snippets]:
                s = str(it.get("snippet") or it.get("text") or "").replace("\n", " ")
                snippets.append(s[: args.max_chars])
            if not snippets:
                continue
            lines = ["这些片段共同的概念是什么？只输出一个短语，不要解释。"]
            for i, s in enumerate(snippets, 1):
                lines.append(f"{i}. {s}")
            prompt = "\n".join(lines)
            f.write(
                json.dumps({"feature_id": fid, "prompt": prompt, "n_snippets": len(snippets)}, ensure_ascii=False)
                + "\n"
            )
            n += 1
    print(f"features={n} out={args.out}")


if __name__ == "__main__":
    main()
