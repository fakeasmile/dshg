r"""CCG-guided concept selection vs top-AUC / random (gold concept scores).

Protocol
  fit    7,776 train examples   (label head fitting)
  select   864 train examples   (held-out selection signal, never used for fitting)
  val      960 official split   (final evaluation, untouched)

Start from a small seed set, then greedily add the candidate concept with the
largest held-out F1 gain (CCG).  Compare against adding the same number of
top-AUC concepts and against random concepts.

Outputs ``results/sdcbm/ccg_select.json``.

Run:
    python scripts\sdcbm_ccg_select.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdcbm_v2 as v2  # noqa: E402
import sdcbm_seed_sweep as sweep  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--concept_train", type=Path, default=v2.CONCEPT_TRAIN)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "sdcbm")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--select_size", type=float, default=0.1)
    p.add_argument("--max_steps", type=int, default=12)
    p.add_argument("--min_gain", type=float, default=0.001)
    return p.parse_args()


def fit_head(X, y, cols):
    arr = X[:, cols]
    sc = StandardScaler().fit(arr)
    clf = LogisticRegression(max_iter=3000, C=0.5)
    clf.fit(sc.transform(arr), y)
    return sc, clf


def score(sc, clf, X, y, cols) -> Dict[str, float]:
    p = clf.predict_proba(sc.transform(X[:, cols]))[:, 1]
    pred = (p >= 0.5).astype(int)
    return {"macro_f1": float(f1_score(y, pred, average="macro")), "auc": float(roc_auc_score(y, p))}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = v2.load_json(args.train)
    train_rows, val_rows = v2.split_train_val(rows, args.val_ratio, args.seed)
    concept_map = v2.load_concept_map(args.concept_train)

    def matrix(items):
        X, y = [], []
        for r in items:
            c = str(r["content"])
            if c not in concept_map:
                continue
            X.append(concept_map[c])
            y.append(int(r["toxic"]))
        return np.stack(X), np.asarray(y)

    X_tr_all, y_tr_all = matrix(train_rows)
    X_va, y_va = matrix(val_rows)
    X_fit, X_sel, y_fit, y_sel = train_test_split(
        X_tr_all, y_tr_all, test_size=args.select_size, random_state=2027, stratify=y_tr_all
    )
    print(f"fit={len(y_fit)} select={len(y_sel)} val={len(y_va)} concepts={X_fit.shape[1]}", flush=True)

    # rank by AUC on fit for the top-AUC baseline
    aucs = np.asarray([roc_auc_score(y_fit, X_fit[:, j]) for j in range(X_fit.shape[1])])
    order_auc = list(np.argsort(-aucs))

    results: Dict[str, Any] = {"fit": len(y_fit), "select": len(y_sel), "val": len(y_va), "runs": []}
    for start_n in [3, 14]:
        seed_specs = sweep.SEED_ORDER[:start_n]
        seed_adj = [n for t, n in seed_specs if t == "adj"]
        seed_tgt = [n for t, n in seed_specs if t == "tgt"]
        # map the seed names to 132-score indices; target groups are not in the 132 pool,
        # so the gold-score experiment uses the adjective seeds only.
        seed_cols = []
        for name in seed_adj:
            matches = [i for i, a in enumerate(v2.load_adjectives(v2.ADJ_CSV)) if a["adjective"].strip().lower() == name]
            if matches:
                seed_cols.append(matches[0])
        seed_cols = list(dict.fromkeys(seed_cols))

        sc, clf = fit_head(X_fit, y_fit, seed_cols)
        cur_sel = score(sc, clf, X_sel, y_sel, seed_cols)["macro_f1"]
        cur_val = score(sc, clf, X_va, y_va, seed_cols)["macro_f1"]
        selected = list(seed_cols)
        remaining = [j for j in range(X_fit.shape[1]) if j not in selected]
        curve = [{"k": len(selected), "select_f1": cur_sel, "val_f1": cur_val}]
        print(f"start={start_n} seeds={seed_cols} select_f1={cur_sel:.4f} val_f1={cur_val:.4f}", flush=True)

        for step in range(args.max_steps):
            best = (-1.0, None)
            for j in remaining:
                sc2, clf2 = fit_head(X_fit, y_fit, selected + [j])
                f1 = score(sc2, clf2, X_sel, y_sel, selected + [j])["macro_f1"]
                if f1 > best[0]:
                    best = (f1, j)
            gain = best[0] - cur_sel
            if gain < args.min_gain:
                print(f"  stop at {len(selected)} concepts (best gain {gain:.4f})", flush=True)
                break
            selected.append(best[1])
            remaining.remove(best[1])
            cur_sel = best[0]
            sc, clf = fit_head(X_fit, y_fit, selected)
            cur_val = score(sc, clf, X_va, y_va, selected)["macro_f1"]
            curve.append({"k": len(selected), "select_f1": cur_sel, "val_f1": cur_val})
            print(f"  +{best[1]} k={len(selected)} select_f1={cur_sel:.4f} val_f1={cur_val:.4f}", flush=True)

        # top-AUC baseline at the same final size
        k = len(selected)
        top_cols = [j for j in order_auc if j not in seed_cols][: max(0, k - len(seed_cols))]
        top_cols = seed_cols + top_cols
        sc_t, clf_t = fit_head(X_fit, y_fit, top_cols)
        top_val = score(sc_t, clf_t, X_va, y_va, top_cols)["macro_f1"]
        top_sel = score(sc_t, clf_t, X_sel, y_sel, top_cols)["macro_f1"]

        # random baseline
        rng = np.random.default_rng(0)
        rand_vals = []
        for _ in range(20):
            pool = [j for j in range(X_fit.shape[1]) if j not in seed_cols]
            rand_cols = seed_cols + list(rng.choice(pool, size=max(0, k - len(seed_cols)), replace=False))
            sc_r, clf_r = fit_head(X_fit, y_fit, rand_cols)
            rand_vals.append(score(sc_r, clf_r, X_va, y_va, rand_cols)["macro_f1"])

        results["runs"].append(
            {
                "start_n": start_n,
                "seed_cols": seed_cols,
                "selected": selected,
                "curve": curve,
                "final_k": k,
                "ccg_val_f1": curve[-1]["val_f1"],
                "top_auc_val_f1": top_val,
                "top_auc_select_f1": top_sel,
                "random_val_f1_mean": float(np.mean(rand_vals)),
                "random_val_f1_std": float(np.std(rand_vals)),
            }
        )
        print(
            f"final k={k} ccg={curve[-1]['val_f1']:.4f} top_auc={top_val:.4f} "
            f"random={np.mean(rand_vals):.4f}±{np.std(rand_vals):.4f}",
            flush=True,
        )

    (args.out_dir / "ccg_select.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {args.out_dir / 'ccg_select.json'}", flush=True)


if __name__ == "__main__":
    main()
