r"""Measure the Conditional Completeness Gap (CCG).

Residual predictability asks whether a probe on the residual h_perp predicts y.
CCG asks the *conditional* question: does adding h_perp to the concept vector C
improve label prediction?  If not, the residual is redundant with C even though
it is predictive on its own -- the failure mode of residual-based completeness
criteria.

Outputs ``results/sdcbm/ccg.json``.

Run (local PLM is authorised):
    python scripts\sdcbm_ccg.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdcbm_v2 as v2  # noqa: E402
import sdcbm_v3 as v3  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--concept_train", type=Path, default=v2.CONCEPT_TRAIN)
    p.add_argument("--adj_csv", type=Path, default=v2.ADJ_CSV)
    p.add_argument("--plm", type=Path, default=v2.PLM)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "sdcbm")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--concept_weight", type=float, default=0.5)
    p.add_argument("--R", type=int, default=64)
    p.add_argument("--folds", type=int, default=5)
    return p.parse_args()


def cv_scores(X: np.ndarray, y: np.ndarray, folds: int) -> Dict[str, float]:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=2026)
    preds = np.zeros(len(y), dtype=np.float32)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000, C=0.5)
        clf.fit(sc.transform(X[tr]), y[tr])
        preds[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    pred = (preds >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "auc": float(roc_auc_score(y, preds)),
    }


def main() -> None:
    args = parse_args()
    v2.set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    adjectives = v2.load_adjectives(args.adj_csv)
    for name in v2.ADJ_NAMES:
        matches = [i for i, a in enumerate(adjectives) if a["adjective"].strip().lower() == name]
        if not matches:
            raise SystemExit(f"adjective not found: {name}")
        v2.ADJ_IDX[name] = matches[0]

    rows = v2.load_json(args.train)
    train_rows, val_rows = v2.split_train_val(rows, args.val_ratio, args.seed)
    concept_map = v2.load_concept_map(args.concept_train)
    tok = AutoTokenizer.from_pretrained(str(args.plm))
    train_ds = v2.CBMDataset(train_rows, concept_map, tok, args.max_length)
    val_ds = v2.CBMDataset(val_rows, concept_map, tok, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: v2.collate(b, tok.pad_token_id or 0))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=lambda b: v2.collate(b, tok.pad_token_id or 0))
    n_seeds = len(v2.ADJ_NAMES) + len(v2.TARGET_NAMES)

    base = AutoModel.from_pretrained(str(args.plm))
    model = v2.SDCBM(base, base.config.hidden_size, n_concepts=n_seeds, R=args.R).to(device)
    v2.train_model(model, train_loader, device, args.epochs, args.lr, args.head_lr, args.concept_weight, n_seeds, "seed")

    train = v2.infer(model, train_loader, device)
    val = v2.infer(model, val_loader, device)
    W_s = model.concept.weight.detach().cpu().numpy().astype(np.float32)
    b_s = model.concept.bias.detach().cpu().numpy().astype(np.float32)

    def features(h):
        c = v3.sigmoid(h @ W_s.T + b_s)
        r = v3.project_out(h, W_s)
        return c, r

    C_tr, R_tr = features(train["h"])
    C_va, R_va = features(val["h"])

    def fit_eval(X_tr, y_tr, X_va, y_va):
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(max_iter=3000, C=0.5)
        clf.fit(sc.transform(X_tr), y_tr)
        p = clf.predict_proba(sc.transform(X_va))[:, 1]
        pred = (p >= 0.5).astype(int)
        return {
            "accuracy": float(accuracy_score(y_va, pred)),
            "macro_f1": float(f1_score(y_va, pred, average="macro")),
            "auc": float(roc_auc_score(y_va, p)),
        }

    res: Dict[str, Any] = {
        "n_train": int(len(train["y"])),
        "n_val": int(len(val["y"])),
        "n_seeds": n_seeds,
        "concept_only": fit_eval(C_tr, train["y"], C_va, val["y"]),
        "residual_only": fit_eval(R_tr, train["y"], R_va, val["y"]),
        "concept_plus_residual": fit_eval(np.concatenate([C_tr, R_tr], axis=1), train["y"], np.concatenate([C_va, R_va], axis=1), val["y"]),
    }
    res["ccg"] = {
        "accuracy": res["concept_plus_residual"]["accuracy"] - res["concept_only"]["accuracy"],
        "macro_f1": res["concept_plus_residual"]["macro_f1"] - res["concept_only"]["macro_f1"],
        "auc": res["concept_plus_residual"]["auc"] - res["concept_only"]["auc"],
    }
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    (args.out_dir / "ccg.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_dir / 'ccg.json'}", flush=True)


if __name__ == "__main__":
    main()
