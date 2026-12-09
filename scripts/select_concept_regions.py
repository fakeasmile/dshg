r"""Select a minimal sufficient region for every concept.

For each of the 132 concepts we fit a ridge probe on the frozen pooled
representation of each candidate region (target / argument / span / clause /
sentence), estimate its Spearman correlation with the concept score under 5-fold
cross-validation, and pick the *smallest* region whose correlation is within
``eps`` of the best region.

This operationalises concept-level sufficiency (ERASER-style): the selected
region is the smallest evidence the concept needs, and the drop from the best
region is the price of binding.

Outputs ``results/bcb/regions.json``.

Run:
    python scripts\select_concept_regions.py --eps 0.02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_utils import REGIONS  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=WORKSPACE / "results" / "bcb" / "region_cache.npz")
    p.add_argument("--out", type=Path, default=WORKSPACE / "results" / "bcb" / "regions.json")
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--eps_grid", type=str, default="0.0,0.01,0.02,0.05,0.1")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=1.0)
    return p.parse_args()


def cv_predict(X: np.ndarray, Y: np.ndarray, folds: int, alpha: float) -> np.ndarray:
    preds = np.zeros_like(Y, dtype=np.float32)
    kf = KFold(n_splits=folds, shuffle=True, random_state=2026)
    for tr, te in kf.split(X):
        reg = Ridge(alpha=alpha)
        reg.fit(X[tr], Y[tr])
        preds[te] = reg.predict(X[te]).astype(np.float32)
    return preds


def main() -> None:
    args = parse_args()
    data = np.load(args.cache)
    pooled = data["pooled"]  # (N, R, D)
    concepts = data["concepts"]  # (N, K)
    lens = data["lens"]  # (N, R)
    n, r, d = pooled.shape
    k = concepts.shape[1]
    print(f"n={n} regions={r} concepts={k} lens_mean={lens.mean(axis=0)}", flush=True)

    rho = np.zeros((k, r), dtype=np.float32)
    for ri in range(r):
        preds = cv_predict(pooled[:, ri, :], concepts, args.folds, args.alpha)
        for j in range(k):
            if np.std(concepts[:, j]) > 1e-8 and np.std(preds[:, j]) > 1e-8:
                rho[j, ri] = float(spearmanr(concepts[:, j], preds[:, j]).statistic)
        print(f"region={REGIONS[ri]} mean_rho={rho[:, ri].mean():.4f}", flush=True)

    # smallest-first order by average region length
    order = list(np.argsort(lens.mean(axis=0)))
    print("order", [REGIONS[i] for i in order], flush=True)

    per_concept: List[Dict[str, Any]] = []
    for j in range(k):
        best = int(np.argmax(rho[j]))
        per_concept.append(
            {
                "idx": j,
                "rho": {REGIONS[i]: float(rho[j, i]) for i in range(r)},
                "best_region": REGIONS[best],
                "best_rho": float(rho[j, best]),
                "mean_len": {REGIONS[i]: float(lens[:, i].mean()) for i in range(r)},
            }
        )

    grid = [float(x) for x in args.eps_grid.split(",") if x.strip()]
    summary: Dict[str, Any] = {}
    for eps in grid:
        counts = {name: 0 for name in REGIONS}
        sel_len = []
        sel_rho = []
        for j in range(k):
            best = float(rho[j].max())
            chosen = None
            for ri in order:
                if rho[j, ri] >= best - eps:
                    chosen = ri
                    break
            if chosen is None:
                chosen = int(np.argmax(rho[j]))
            counts[REGIONS[chosen]] += 1
            sel_len.append(float(lens[:, chosen].mean()))
            sel_rho.append(float(rho[j, chosen]))
        summary[f"{eps:g}"] = {
            "counts": counts,
            "mean_region_len": float(np.mean(sel_len)),
            "mean_rho": float(np.mean(sel_rho)),
            "mean_rho_loss_vs_best": float(np.mean([rho[j].max() - rho[j, order[0]] for j in range(k)])),
        }
        print(eps, summary[f"{eps:g}"], flush=True)

    # store the requested eps assignment explicitly
    eps = args.eps
    assign = []
    for j in range(k):
        best = float(rho[j].max())
        chosen = None
        for ri in order:
            if rho[j, ri] >= best - eps:
                chosen = ri
                break
        assign.append(REGIONS[chosen] if chosen is not None else REGIONS[int(np.argmax(rho[j]))])

    out = {
        "config": {"eps": eps, "folds": args.folds, "alpha": args.alpha, "regions": REGIONS},
        "summary": summary,
        "assignment": assign,
        "per_concept": per_concept,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("assignment counts", {name: assign.count(name) for name in REGIONS}, flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
