r"""Empirical interpretability diagnostics for the distilled CBM.

- concept pruning curve (ANEC-style, but concepts are unnamed dimensions);
- linear-probe NEC (diagnostic head, not the model's MLP);
- attribute-impurity probes (adapted OIS/NIS proxy, not the original metric).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import XDataset, XCBM, build_span_map, collate, load_json, split_train_val  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("results/xcbm_distill/K128_R64/best.pt"))
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--state_train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--state_test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out", type=Path, default=Path("results/xcbm_analysis/pruning.json"))
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def cv_f1(c: np.ndarray, y: np.ndarray, keep: int, seed: int = 0) -> float:
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    scores = []
    for tr, te in skf.split(c, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        clf.fit(c[tr], y[tr])
        coef = np.abs(clf[-1].coef_).mean(axis=0)
        idx = np.argsort(-coef)[:keep]
        clf2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        clf2.fit(c[tr][:, idx], y[tr])
        pred = clf2.predict(c[te][:, idx])
        scores.append(f1_score(y[te], pred, average="macro"))
    return float(np.mean(scores))


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    cargs = ck["args"]
    tok = AutoTokenizer.from_pretrained(str(args.model_path))
    base = AutoModel.from_pretrained(str(args.model_path))
    model = XCBM(base, base.config.hidden_size, int(cargs["K"]), int(cargs["R"]), use_residual=False, topic_conditioned=bool(cargs.get("topic_conditioned", False)), topic_experts=bool(cargs.get("topic_experts", False)), uniform_subspaces=bool(cargs.get("uniform_subspaces", False)), n_subspaces=int(cargs.get("n_subspaces", 4)), n_heads=int(cargs.get("n_heads", 1))).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    span_map = build_span_map([args.state_train, args.state_test])
    recs = [{"content": str(r["content"]), "label": int(r["toxic"]), "spans": span_map.get(str(r["content"]), [])} for r in val_rows]
    loader = DataLoader(XDataset(recs, tok, 128), batch_size=16, shuffle=False, collate_fn=lambda b: collate(b, tok))
    cs, ys = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        cs.append(out["c"].float().cpu().numpy())
        ys.extend(batch["labels"].cpu().tolist())
    c = np.concatenate(cs, axis=0)
    y = np.array(ys)

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    probe.fit(c, y)
    auc = roc_auc_score(y, probe.predict_proba(c)[:, 1])

    curve = {str(k): cv_f1(c, y, k) for k in [1, 2, 5, 10, 20, 40, 80, 128]}
    out = {
        "n": int(len(y)),
        "concept_dim": int(c.shape[1]),
        "c_to_y_auc_insample": float(auc),
        "pruning_curve": curve,
        "anec_5": curve["5"],
        "anec_avg": float(np.mean(list(curve.values()))),
        "note": "concepts are 128-d unnamed dimensions; pruning is subspace-level, not semantic",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
