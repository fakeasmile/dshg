r"""Clean held-out evaluation: official val is never trained.

- LLM predictions: Qwen3-4B trained on official train (official val excluded).
- CBM: GR-MSCB trained on a 7,680 subset of official train; official val excluded.
- CBM temperature fit on the internal 960 val (subset of official train).
- LLM temperature fixed at 1.0; fusion 50/50; threshold fixed at 0.5.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def key(r):
    return str(r.get("content", r.get("text", "")))


def prob(r):
    return float(r.get("p_full", r.get("prob")))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_t(p, t):
    return 1 / (1 + np.exp(-logit(p) / t))


def fit_t(p, y):
    z = logit(p)

    def nll(t):
        q = np.clip(1 / (1 + np.exp(-z / t)), 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    return float(minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm_val", type=Path, default=Path("results/llm_classifier/val_predictions.jsonl"))
    ap.add_argument("--cbm_test", type=Path, default=Path("results/final_cleanval_mscb/test_predictions.jsonl"))
    ap.add_argument("--cbm_val", type=Path, default=Path("results/xcbm_cleanval_mscb/K128_R64/val_predictions.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/fusion/cleanval_mscb.json"))
    args = ap.parse_args()
    llm = {key(r): r for r in read(args.llm_val)}
    cbm = {key(r): r for r in read(args.cbm_test)}
    cv = {key(r): r for r in read(args.cbm_val)}
    ks = [k for k in cbm if k in llm]
    y = np.array([int(cbm[k]["label"]) for k in ks])
    pl = np.array([prob(llm[k]) for k in ks])
    pc = np.array([prob(cbm[k]) for k in ks])
    vy = np.array([int(cv[k]["label"]) for k in cv])
    vp = np.array([prob(cv[k]) for k in cv])
    tc = fit_t(vp, vy)
    p = (pl + apply_t(pc, tc)) / 2
    pred = (p >= 0.5).astype(int)
    out = {
        "n": int(len(y)),
        "cbm_temperature": tc,
        "llm_temperature": 1.0,
        "threshold": 0.5,
        "fusion_f1": float(f1_score(y, pred, average="macro")),
        "fusion_acc": float(accuracy_score(y, pred)),
        "fusion_auc": float(roc_auc_score(y, p)),
        "llm_f1": float(f1_score(y, (pl >= 0.5).astype(int), average="macro")),
        "cbm_f1": float(f1_score(y, (pc >= 0.29).astype(int), average="macro")),
    }
    rng = np.random.default_rng(2026)
    fs, ds = [], []
    for _ in range(5000):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        fs.append(f1_score(yy, pred[idx], average="macro"))
        ds.append(fs[-1] - f1_score(yy, (pl[idx] >= 0.5).astype(int), average="macro"))
    out["fusion_ci95"] = [float(np.percentile(fs, 2.5)), float(np.percentile(fs, 97.5))]
    out["delta_vs_llm"] = float(np.mean(ds))
    out["delta_ci95"] = [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
    cf = pred == (y == 1)
    cl = (pl >= 0.5) == (y == 1)
    b01, b10 = int(np.sum(cf & ~cl)), int(np.sum(~cf & cl))
    out["mcnemar"] = {"fusion_right_llm_wrong": b01, "fusion_wrong_llm_right": b10, "p": float(binomtest(b01, b01 + b10, 0.5).pvalue) if b01 + b10 else 1.0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(args.out.parent / "cleanval_mscb_predictions.jsonl", "w", encoding="utf-8") as f:
        for k, yy, pp, pr in zip(ks, y, p, pred):
            f.write(json.dumps({"content": k, "label": int(yy), "prob": float(pp), "pred": int(pr)}, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
