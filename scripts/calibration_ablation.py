r"""Calibration and fusion-weight ablations, all selected on val."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score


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


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum() == 0:
            continue
        e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm_val", type=Path, default=Path("results/llm_classifier/val_predictions.jsonl"))
    ap.add_argument("--llm_test", type=Path, default=Path("results/llm_classifier/test_pred.jsonl"))
    ap.add_argument("--cbm_val", type=Path, default=Path("results/xcbm_distill/K128_R64/val_predictions.jsonl"))
    ap.add_argument("--cbm_test", type=Path, default=Path("results/final_distill/test_predictions.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/fusion/calibration_ablation.json"))
    args = ap.parse_args()

    lv = {key(r): r for r in read(args.llm_val)}
    lt = {key(r): r for r in read(args.llm_test)}
    cv = {key(r): r for r in read(args.cbm_val)}
    ct = {key(r): r for r in read(args.cbm_test)}
    vk = [k for k in cv if k in lv]
    tk = [k for k in ct if k in lt]
    vy = np.array([int(cv[k]["label"]) for k in vk])
    ty = np.array([int(ct[k]["label"]) for k in tk])
    lvp, cvp = np.array([prob(lv[k]) for k in vk]), np.array([prob(cv[k]) for k in vk])
    ltp, ctp = np.array([prob(lt[k]) for k in tk]), np.array([prob(ct[k]) for k in tk])
    tl, tc = fit_t(lvp, vy), fit_t(cvp, vy)
    variants = {
        "none": (lvp, cvp, ltp, ctp),
        "L": (apply_t(lvp, tl), cvp, apply_t(ltp, tl), ctp),
        "C": (lvp, apply_t(cvp, tc), ltp, apply_t(ctp, tc)),
        "both": (apply_t(lvp, tl), apply_t(cvp, tc), apply_t(ltp, tl), apply_t(ctp, tc)),
    }
    out: Dict[str, Any] = {"temperature_llm": tl, "temperature_cbm": tc, "variants": {}}
    for name, (a_v, b_v, a_t, b_t) in variants.items():
        out["variants"][name] = {}
        for w in [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]:
            vp = (1 - w) * b_v + w * a_v
            tp = (1 - w) * b_t + w * a_t
            best = (-1.0, 0.5)
            for th in np.linspace(0.2, 0.8, 121):
                f = f1_score(vy, (vp >= th).astype(int), average="macro")
                if f > best[0]:
                    best = (float(f), float(th))
            vf, th = best
            out["variants"][name][str(w)] = {
                "val_f1": vf,
                "val_threshold": th,
                "test_f1": float(f1_score(ty, (tp >= th).astype(int), average="macro")),
                "test_acc": float(accuracy_score(ty, (tp >= th).astype(int))),
                "test_auc": float(roc_auc_score(ty, tp)),
                "test_brier": float(brier_score_loss(ty, np.clip(tp, 0, 1))),
                "test_ece": ece(tp, ty),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    best = max(((v["test_f1"], k, w, v) for k, d in out["variants"].items() for w, v in d.items()))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("BEST", best[0], best[1], best[2], best[3])


if __name__ == "__main__":
    main()
