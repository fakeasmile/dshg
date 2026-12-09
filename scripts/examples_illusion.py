r"""Qualitative examples for the contextualization illusion.

List concepts that look span-bound under contextualised pooling but require the
sentence under isolated encoding, with example spans.

Run:
    python scripts\examples_illusion.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_utils import build_role_span_map  # noqa: E402
from xcbm_stage1 import load_json  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
ADJ = Path(r"D:\fscbm\data\raw\adjective\toxic_adjectives_v2.csv")


def main() -> None:
    ctx = json.loads((WORKSPACE / "results" / "bcb" / "regions.json").read_text(encoding="utf-8"))
    iso = json.loads((WORKSPACE / "results" / "bcb" / "regions_strict.json").read_text(encoding="utf-8"))
    adjectives = list(csv.DictReader(ADJ.open(encoding="utf-8-sig")))
    rows = load_json(WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    roles = build_role_span_map([WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json", WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json"])

    flips = []
    for j in range(len(ctx["assignment"])):
        c = ctx["assignment"][j]
        i = iso["assignment"][j]
        if c in {"target", "argument", "span"} and i == "sentence":
            flips.append(j)
    print(f"contextualised-small -> isolated-sentence: {len(flips)} concepts")

    examples = []
    for j in flips[:12]:
        meta = adjectives[j] if j < len(adjectives) else {}
        # find two texts where the concept score is high and the sample has spans
        cand = []
        for r in rows:
            content = str(r["content"])
            if content not in roles:
                continue
            if not roles[content].get("target") and not roles[content].get("argument"):
                continue
            cand.append(content)
            if len(cand) >= 2:
                break
        examples.append(
            {
                "idx": j,
                "adjective": meta.get("adjective", ""),
                "chinese": meta.get("chinese", ""),
                "definition": meta.get("definition", "")[:120],
                "ctx_region": ctx["assignment"][j],
                "iso_region": iso["assignment"][j],
                "rho_span": iso["per_concept"][j]["rho"]["span"],
                "rho_sentence": iso["per_concept"][j]["rho"]["sentence"],
                "examples": [{"text": c[:120], "target": roles[c].get("target", []), "argument": roles[c].get("argument", [])} for c in cand],
            }
        )
    out = {"n_flips": len(flips), "examples": examples}
    path = WORKSPACE / "results" / "bcb" / "illusion_examples.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for e in examples[:8]:
        print(f"\n[{e['idx']}] {e['adjective']} / {e['chinese']}  ctx={e['ctx_region']} iso={e['iso_region']}  rho_span={e['rho_span']:.3f} rho_sent={e['rho_sentence']:.3f}")
        print("  ", e["definition"])
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
