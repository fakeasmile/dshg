"""Build the definitional-CBM dataset from TOXICN's own taxonomy.

Each record keeps the label and the three definitional terms:
    type       0 non-toxic / 1 offensive / 2 hate
    target     [lgbt, region, gender, race, other]  (only defined when type == 2)
    expression 0 n/a / 1 explicit / 2 implicit / 3 narrative (only when type == 2)

The fixed definition used downstream is
    toxic = (type >= 1),  hate = (type == 2)
which is exactly the dataset's own construction rule (verified: 0 violations).

Usage:
    python scripts/build_taxonomy.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "TOXICN"
OUT = ROOT / "data" / "taxonomy"


def main() -> None:
    train = json.load(open(RAW / "train.json", encoding="utf-8"))
    test = json.load(open(RAW / "test.json", encoding="utf-8"))
    by_text = {r["content"]: r for r in train + test}

    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        rows = [json.loads(line) for line in open(ROOT / "data" / "llm_classification" / f"{split}.jsonl", encoding="utf-8")]
        out = []
        for r in rows:
            src = by_text[r["text"]]
            out.append({
                "text": r["text"],
                "label": int(src["toxic"]),
                "type": int(src["toxic_type"]),
                "target": [int(x) for x in src["target"]],
                "expression": int(src["expression"]),
            })
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(out)
        pos = sum(r["label"] for r in out)
        print(split, n, "pos", pos, "type", sorted({r["type"] for r in out}))


if __name__ == "__main__":
    main()
