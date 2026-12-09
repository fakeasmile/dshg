r"""Temperature-calibrate LLM and CBM on val, then fuse on test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score


def read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def key(r):
    return str(r.get("content", r.get("text", "")))


def prob(r):
    return float(r.get("p_full", r.get("prob")))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_t(p, y):
    z = logit(p)

    def nll(t):
        q = 1 / (1 + np.exp(-z / t))
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_t(p, t):
    z = logit(p) / t
    return 1 / (1 + np.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm_val", type=Path, default=Path("results/llm_classifier/val_predictions.jsonl"))
    ap.add_argument("--llm_test", type=Path, default=Path("results/llm_classifier/test_pred.jsonl"))
    ap.add_argument("--cbm_val", type=Path, default=Path("results/xcbm_distill/K128_R64/val_predictions.jsonl"))
    ap.add_argument("--cbm_test", type=Path, default=Path("results/final_distill/test_predictions.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/fusion/calibrated.json"))
    args = ap.parse_args()

    lv = {key(r): r for r in read(args.llm_val)}
    lt = {key(r): r for r in read(args.llm_test)}
    cv = {key(r): r for r in read(args.cbm_val)}
    ct = {key(r): r for r in read(args.cbm_test)}
    vk = [k for k in cv if k in lv]
    tk = [k for k in ct if k in lt]
    vy = np.array([int(cv[k]["label"]) for k in vk])
    ty = np.array([int(ct[k]["label"]) for k in tk])
    lvp = np.array([prob(lv[k]) for k in vk])
    cvp = np.array([prob(cv[k]) for k in vk])
    ltp = np.array([prob(lt[k]) for k in tk])
    ctp = np.array([prob(ct[k]) for k in tk])

    t_l = fit_t(lvp, vy)
    t_c = fit_t(cvp, vy)
    lvp_c, cvp_c = apply_t(lvp, t_l), apply_t(cvp, t_c)
    ltp_c, ctp_c = apply_t(ltp, t_l), apply_t(ctp, t_c)
    out = {"temperature_llm": t_l, "temperature_cbm": t_c, "val_logloss": {}, "test": {}}
    for name, p, y in [("llm", lvp, vy), ("cbm", cvp, vy), ("fusion", (lvp + cvp) / 2, vy)]:
        out["val_logloss"][name] = float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))
    for name, p, y in [("llm_cal", lvp_c, vy), ("cbm_cal", cvp_c, vy), ("fusion_cal", (lvp_c + cvp_c) / 2, vy)]:
        out["val_logloss"][name] = float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))

    pairs = [
        ("llm", lvp, ltp),
        ("cbm", cvp, ctp),
        ("fusion", (lvp + cvp) / 2, (ltp + ctp) / 2),
        ("llm_cal", lvp_c, ltp_c),
        ("cbm_cal", cvp_c, ctp_c),
        ("fusion_cal", (lvp_c + cvp_c) / 2, (ltp_c + ctp_c) / 2),
    ]
    for name, vp, tp in pairs:
        best = (-1.0, 0.5)
        for t in np.linspace(0.2, 0.8, 121):
            f = f1_score(vy, (vp >= t).astype(int), average="macro")
            if f > best[0]:
                best = (float(f), float(t))
        vf, t = best
        out["test"][name] = {
            "val_f1": vf,
            "val_threshold": t,
            "test_f1_at_val_threshold": float(f1_score(ty, (tp >= t).astype(int), average="macro")),
            "test_f1_at_0.5": float(f1_score(ty, (tp >= 0.5).astype(int), average="macro")),
            "test_auc": float(roc_auc_score(ty, tp)),
            "test_accuracy": float(accuracy_score(ty, (tp >= t).astype(int))),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    t = out["test"]["fusion_cal"]["val_threshold"]
    fp = (ltp_c + ctp_c) / 2
    stem = args.out.stem
    with open(args.out.parent / f"{stem}_test_predictions.jsonl", "w", encoding="utf-8") as f:
        for k, y, p in zip(tk, ty, fp):
            f.write(json.dumps({"content": k, "label": int(y), "prob": float(p), "pred": int(p >= t)}, ensure_ascii=False) + "\n")
    vp = (lvp_c + cvp_c) / 2
    with open(args.out.parent / f"{stem}_val_predictions.jsonl", "w", encoding="utf-8") as f:
        for k, y, p in zip(vk, vy, vp):
            f.write(json.dumps({"content": k, "label": int(y), "prob": float(p), "pred": int(p >= t)}, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
