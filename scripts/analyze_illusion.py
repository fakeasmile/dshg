r"""Summarise the contextualization illusion from the two region-selection runs.

Contextualised pooling vs isolated region encoding: for each eps, how many of the
132 concepts are assigned to a region smaller than the sentence?

Run:
    python scripts\analyze_illusion.py
"""
from __future__ import annotations

import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SMALL = {"target", "argument", "span", "clause"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ctx = load(WORKSPACE / "results" / "bcb" / "regions.json")
    iso = load(WORKSPACE / "results" / "bcb" / "regions_strict.json")
    rows = []
    for eps in ["0", "0.01", "0.02", "0.05", "0.1"]:
        c = ctx["summary"][eps]["counts"]
        i = iso["summary"][eps]["counts"]
        rows.append(
            {
                "eps": float(eps),
                "contextualised_sub_sentence": sum(c[k] for k in SMALL),
                "contextualised_sentence": c["sentence"],
                "contextualised_span_or_smaller": c["target"] + c["argument"] + c["span"],
                "isolated_sub_sentence": sum(i[k] for k in SMALL),
                "isolated_sentence": i["sentence"],
                "isolated_span_or_smaller": i["target"] + i["argument"] + i["span"],
                "contextualised_rho": ctx["summary"][eps]["mean_rho"],
                "isolated_rho": iso["summary"][eps]["mean_rho"],
            }
        )
    out = {"n_concepts": 132, "rows": rows}
    path = WORKSPACE / "results" / "bcb" / "illusion.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'eps':>5} {'ctx<=span':>9} {'ctx<sent':>8} {'iso<=span':>9} {'iso<sent':>8} {'ctx_rho':>8} {'iso_rho':>8}")
    for r in rows:
        print(
            f"{r['eps']:>5} {r['contextualised_span_or_smaller']:>9} {r['contextualised_sub_sentence']:>8} "
            f"{r['isolated_span_or_smaller']:>9} {r['isolated_sub_sentence']:>8} "
            f"{r['contextualised_rho']:>8.4f} {r['isolated_rho']:>8.4f}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
