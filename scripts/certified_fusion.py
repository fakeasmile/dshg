r"""Risk control for calibrated fusion (CCF)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import beta


def read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def upper(errors: int, n: int, delta: float) -> float:
    if n == 0:
        return 1.0
    return float(beta.ppf(1 - delta, errors + 1, max(1, n - errors)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=Path, default=Path("results/fusion/calibrated_val_predictions.jsonl"))
    ap.add_argument("--test", type=Path, default=Path("results/fusion/calibrated_test_predictions.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/certified/fusion_certificate.json"))
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.465)
    args = ap.parse_args()
    v, t = read(args.val), read(args.test)
    vy = np.array([int(r["label"]) for r in v])
    vp = np.array([float(r["prob"]) for r in v])
    ty = np.array([int(r["label"]) for r in t])
    tp = np.array([float(r["prob"]) for r in t])
    vs = 1 - np.maximum(vp, 1 - vp)
    ts = 1 - np.maximum(tp, 1 - tp)
    grid = np.linspace(0, 0.95, 191)
    out: Dict[str, Any] = {"delta": args.delta, "n_val": len(v), "n_test": len(t), "alphas": {}}
    for alpha in [0.05, 0.1, 0.15, 0.2]:
        best_lam, best_cov = 0.0, 0.0
        for lam in grid:
            m = vs <= lam
            n = int(m.sum())
            if n < 30:
                continue
            err = int(((vp[m] >= args.threshold).astype(int) != vy[m]).sum())
            if upper(err, n, args.delta / len(grid)) <= alpha:
                cov = n / len(v)
                if cov > best_cov:
                    best_cov, best_lam = cov, float(lam)
        m = ts <= best_lam
        n = int(m.sum())
        err = int(((tp[m] >= args.threshold).astype(int) != ty[m]).sum())
        out["alphas"][str(alpha)] = {
            "lambda": best_lam,
            "val_coverage": float(best_cov),
            "test_coverage": float(n / len(t)),
            "test_risk": float(err / max(1, n)),
            "test_accuracy": float(1 - err / max(1, n)),
            "n_accepted": n,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
