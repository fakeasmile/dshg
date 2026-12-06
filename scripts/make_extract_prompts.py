"""Stage 0: build simple zero-shot prompts for target/predicate extraction.

One instruction, one JSON output. No labels, no few-shot examples.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


PROMPT = """读下面句子。只有针对身份群体（性别、种族、地域、性取向等）的侮辱、贬低或排斥才算攻击；普通争论、抱怨、骂人不算。
找出被攻击的目标和攻击它的谓述；两个片段必须逐字来自原句，谓述不超过 12 个字。
只输出 JSON：{{"target":"...","predicate":"..."}}；没有这种攻击就输出 {{"target":null,"predicate":null}}。
句子：{text}"""


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=Path, default=Path("results/diag/samples.jsonl"))
    p.add_argument("--out", type=Path, default=Path("results/diag/extract_prompts.jsonl"))
    args = p.parse_args()

    samples = read_jsonl(args.samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in samples:
            prompt = PROMPT.format(text=rec["text"])
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "text": rec["text"],
                        "label": rec.get("label"),
                        "topic": rec.get("topic"),
                        "prompt": prompt,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"samples={len(samples)} prompts={args.out}")
    print("--- first prompt ---")
    print(PROMPT.format(text=samples[0]["text"]) if samples else "(empty)")


if __name__ == "__main__":
    main()
