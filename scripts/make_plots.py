r"""Paper figures: reliability diagram and coverage-risk curve."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def key(r):
    return str(r.get("content", r.get("text", "")))


def prob(r):
    return float(r.get("p_full", r.get("prob")))


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum() == 0:
            continue
        xs.append(float(p[m].mean()))
        ys.append(float(y[m].mean()))
        ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def main():
    out = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    llm = {key(r): r for r in read(Path("results/llm_classifier/test_pred.jsonl"))}
    cbm = {key(r): r for r in read(Path("results/final_mscb_uniform/test_predictions.jsonl"))}
    fus = {key(r): r for r in read(Path("results/fusion/calibrated_mscb_test_predictions.jsonl"))}
    ks = [k for k in fus if k in llm and k in cbm]
    y = np.array([int(fus[k]["label"]) for k in ks])
    series = {
        "LLM": np.array([prob(llm[k]) for k in ks]),
        "GR-MSCB": np.array([prob(cbm[k]) for k in ks]),
        "CCF fusion": np.array([prob(fus[k]) for k in ks]),
    }
    plt.figure(figsize=(4.2, 3.6))
    plt.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="perfect")
    for name, p in series.items():
        xs, ys, _ = reliability(p, y)
        plt.plot(xs, ys, marker="o", markersize=3, linewidth=1.4, label=name)
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title("Reliability (TOXICN test)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "reliability.png", dpi=220)
    plt.close()

    cert = json.loads(Path("results/certified/fusion_mscb_certificate.json").read_text(encoding="utf-8"))
    alphas = sorted(float(a) for a in cert["alphas"])
    cov = [cert["alphas"][str(a)]["test_coverage"] for a in alphas]
    risk = [cert["alphas"][str(a)]["test_risk"] for a in alphas]
    plt.figure(figsize=(4.2, 3.4))
    plt.plot(cov, risk, marker="o", linewidth=1.6)
    for a, c, r in zip(alphas, cov, risk):
        plt.annotate(f"α={a:g}", (c, r), textcoords="offset points", xytext=(4, 5), fontsize=7)
    plt.xlabel("Coverage")
    plt.ylabel("Selective risk")
    plt.title("CCF coverage-risk")
    plt.tight_layout()
    plt.savefig(out / "coverage_risk.png", dpi=220)
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    main()
