r"""Verify the key reported numbers against on-disk artifacts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(rel: str):
    p = ROOT / rel
    if not p.exists():
        raise FileNotFoundError(rel)
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    checks = []

    ccf = load("results/fusion/calibrated_mscb.json")
    checks.append(("CCF official test F1", ccf["test"]["fusion_cal"]["test_f1_at_val_threshold"], 0.8523))

    clean = load("results/fusion/cleanval_mscb.json")
    checks.append(("CCF clean held-out F1", clean["fusion_f1"], 0.8406))
    checks.append(("Clean LLM F1", clean["llm_f1"], 0.8289))
    checks.append(("Clean CBM F1", clean["cbm_f1"], 0.8216))

    tc = load("results/xcbm_analysis/tc_uniform.json")
    checks.append(("GR-MSCB uniform test F1", tc["test_f1"], 0.8406))

    internal = load("results/final_internal_mscb/test_metrics.json")
    checks.append(("Internal test F1", internal["macro_f1"], 0.8186))

    cert = load("results/certified/fusion_mscb_certificate.json")
    checks.append(("Certificate alpha=0.1 coverage", cert["alphas"]["0.1"]["test_coverage"], 0.5736))
    checks.append(("Certificate alpha=0.1 risk", cert["alphas"]["0.1"]["test_risk"], 0.0470))

    print(f"{'metric':40s} {'artifact':>10s} {'reported':>10s} {'ok':>5s}")
    all_ok = True
    for name, value, expected in checks:
        ok = abs(float(value) - float(expected)) < 0.002
        all_ok &= ok
        print(f"{name:40s} {float(value):10.4f} {expected:10.4f} {str(ok):>5s}")
    print("ALL_OK" if all_ok else "MISMATCH")


if __name__ == "__main__":
    main()
