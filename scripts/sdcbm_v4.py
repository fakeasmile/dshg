r"""SD-CBM v4: greedy label-predictive orthogonal discovery.

Instead of clustering the residual, we repeatedly fit a label probe on the
orthogonal complement of the current concept directions and deflate the fitted
direction.  Each discovered direction is therefore (i) orthogonal to the seeds
and to previous discoveries and (ii) predictive of the label that the seeds
cannot explain.

Outputs ``results/sdcbm/v4.json``.

Run (local PLM is authorised):
    python scripts\sdcbm_v4.py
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
from sklearn.metrics import roc_auc_score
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
    p.add_argument("--n_discover", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--concept_weight", type=float, default=0.5)
    p.add_argument("--R", type=int, default=64)
    return p.parse_args()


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
    C_s_train = v3.sigmoid(train["h"] @ W_s.T + b_s)
    C_s_val = v3.sigmoid(val["h"] @ W_s.T + b_s)

    res: Dict[str, Any] = {
        "seeds": v2.ADJ_NAMES + v2.TARGET_NAMES,
        "seed_linear_head": v3.linear_head_metrics(C_s_train, train["y"], C_s_val, val["y"]),
    }
    print("seed", json.dumps(res["seed_linear_head"], ensure_ascii=False), flush=True)

    Hp_train = v3.project_out(train["h"], W_s)
    Hp_val = v3.project_out(val["h"], W_s)
    sc = StandardScaler().fit(Hp_train)
    Ztr0 = sc.transform(Hp_train).astype(np.float32)
    Zva0 = sc.transform(Hp_val).astype(np.float32)
    Ztr, Zva = Ztr0.copy(), Zva0.copy()

    W_list: List[np.ndarray] = []
    b_list: List[float] = []
    aucs: List[float] = []
    for k in range(args.n_discover):
        clf = LogisticRegression(max_iter=3000, C=0.5)
        clf.fit(Ztr, train["y"])
        w = clf.coef_[0].astype(np.float32)
        b = float(clf.intercept_[0])
        auc = float(roc_auc_score(val["y"], clf.predict_proba(Zva)[:, 1]))
        aucs.append(auc)
        W_list.append(w)
        b_list.append(b)
        denom = float(w @ w) + 1e-8
        Ztr = Ztr - (Ztr @ w / denom)[:, None] * w
        Zva = Zva - (Zva @ w / denom)[:, None] * w
        print(f"discover {k}: residual_auc={auc:.4f}", flush=True)
        if auc < 0.55:
            break

    W_d = np.stack(W_list, axis=0) if W_list else np.zeros((0, W_s.shape[1]), dtype=np.float32)
    b_d = np.asarray(b_list, dtype=np.float32)
    C_d_train = v3.sigmoid(Ztr0 @ W_d.T + b_d) if len(W_list) else np.zeros((len(train["y"]), 0), dtype=np.float32)
    C_d_val = v3.sigmoid(Zva0 @ W_d.T + b_d) if len(W_list) else np.zeros((len(val["y"]), 0), dtype=np.float32)
    X_train = np.concatenate([C_s_train, C_d_train], axis=1)
    X_val = np.concatenate([C_s_val, C_d_val], axis=1)
    res["seed_plus_discover"] = v3.linear_head_metrics(X_train, train["y"], X_val, val["y"])
    res["discovered_aucs"] = aucs
    res["n_discovered"] = int(len(W_list))
    res["final_residual_auc"] = aucs[-1] if aucs else float(roc_auc_score(val["y"], np.zeros_like(val["y"])))
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    (args.out_dir / "v4.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_dir / 'v4.json'}", flush=True)


if __name__ == "__main__":
    main()
