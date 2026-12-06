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
    p.add_argument("--context_chars", type=int, default=20)
    p.add_argument("--max_chars", type=int, default=120)
    return p.parse_args()


def make_snippet(item: Dict[str, Any], context_chars: int, max_chars: int) -> str:
    text = str(item.get("text") or "")
    start = item.get("char_start")
    end = item.get("char_end")
    if text and isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
        s = max(0, start - context_chars)
        e = min(len(text), end + context_chars)
        return text[s:e].replace("\n", " ")[:max_chars]
    return str(item.get("snippet") or text or "").replace("\n", " ")[:max_chars]


def main() -> None:
    args = parse_args()
    tops: Dict[str, List[Dict[str, Any]]] = json.loads(args.tops.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for fid, items in tops.items():
            snippets = []
            for it in items[: args.max_snippets]:
                snippets.append(make_snippet(it, args.context_chars, args.max_chars))
            if not snippets:
                continue
            lines = [
                "下面片段都激活同一个特征。用一个具体短语命名它，不要用“社会、现象、文化、偏见、差异、多样性”这类抽象词。"
            ]
            for i, s in enumerate(snippets, 1):
                lines.append(f"{i}. {s}")
            lines.append("只输出短语，不要解释。")
            prompt = "\n".join(lines)
            f.write(
                json.dumps({"feature_id": fid, "prompt": prompt, "n_snippets": len(snippets)}, ensure_ascii=False)
                + "\n"
            )
            n += 1
    print(f"features={n} out={args.out}")


if __name__ == "__main__":
    main()
