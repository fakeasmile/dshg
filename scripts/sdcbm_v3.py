r"""SD-CBM v3: orthogonal residual discovery.

Stage 1 trains the designed seed CBM (same as v2) and freezes the backbone.
Stage 2 projects the sentence representation h onto the orthogonal complement of
the seed concept directions, clusters the residual, and turns each cluster into
a new concept direction.  A linear label head then compares seeds only vs
seeds+discovered, and the residual probe after projecting out *all* concept
directions measures linear completeness.

Outputs ``results/sdcbm/v3.json``.

Run (local PLM is authorised):
    python scripts\sdcbm_v3.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdcbm_v2 as v2  # noqa: E402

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


def project_out(H: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Remove the row space of W from H (least squares projection)."""
    G = W @ W.T + 1e-4 * np.eye(W.shape[0], dtype=np.float32)
    coef = H @ W.T @ np.linalg.inv(G)
    return H - coef @ W


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def linear_head_metrics(X_train, y_train, X_val, y_val) -> Dict[str, Any]:
    sc = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=3000, C=0.5)
    clf.fit(sc.transform(X_train), y_train)
    p = clf.predict_proba(sc.transform(X_val))[:, 1]
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_val, pred)),
        "macro_f1": float(f1_score(y_val, pred, average="macro")),
        "auc": float(roc_auc_score(y_val, p)),
        "n_concepts": int(X_train.shape[1]),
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
    C_s_train = sigmoid(train["h"] @ W_s.T + b_s)
    C_s_val = sigmoid(val["h"] @ W_s.T + b_s)

    res: Dict[str, Any] = {
        "seeds": v2.ADJ_NAMES + v2.TARGET_NAMES,
        "seed_linear_head": linear_head_metrics(C_s_train, train["y"], C_s_val, val["y"]),
    }
    print("seed", json.dumps(res["seed_linear_head"], ensure_ascii=False), flush=True)

    # orthogonal residual discovery
    Hp_train = project_out(train["h"], W_s)
    Hp_val = project_out(val["h"], W_s)
    sc = StandardScaler().fit(Hp_train)
    Hp_train_s = sc.transform(Hp_train).astype(np.float32)
    Hp_val_s = sc.transform(Hp_val).astype(np.float32)
    km = KMeans(n_clusters=args.n_discover, random_state=0, n_init=10)
    clusters = km.fit_predict(Hp_train_s)
    probes = []
    for k in range(args.n_discover):
        members = (clusters == k).astype(int)
        if members.sum() < 20:
            continue
        clf = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
        clf.fit(Hp_train_s, members)
        w = clf.coef_[0].astype(np.float32)
        # convert standardised-space probe back to raw h_perp space
        w_raw = w / sc.scale_.astype(np.float32)
        b_raw = float(clf.intercept_[0] - np.dot(w, sc.mean_.astype(np.float32) / sc.scale_.astype(np.float32)))
        probes.append((w_raw, b_raw))
    W_d = np.stack([p[0] for p in probes], axis=0) if probes else np.zeros((0, W_s.shape[1]), dtype=np.float32)
    b_d = np.asarray([p[1] for p in probes], dtype=np.float32) if probes else np.zeros((0,), dtype=np.float32)
    # orthogonalise discovered directions against seeds and each other
    if len(probes):
        W_all = np.concatenate([W_s, W_d], axis=0)
        # gram-schmidt on discovered rows
        ortho = []
        for row in W_d:
            v = row.copy()
            for u in list(W_s) + ortho:
                v -= (v @ u) / (u @ u + 1e-8) * u
            ortho.append(v)
        W_d = np.stack(ortho, axis=0)
    C_d_train = sigmoid(train["h"] @ W_d.T + b_d) if len(probes) else np.zeros((len(train["y"]), 0), dtype=np.float32)
    C_d_val = sigmoid(val["h"] @ W_d.T + b_d) if len(probes) else np.zeros((len(val["y"]), 0), dtype=np.float32)

    X_train = np.concatenate([C_s_train, C_d_train], axis=1)
    X_val = np.concatenate([C_s_val, C_d_val], axis=1)
    res["seed_plus_discover"] = linear_head_metrics(X_train, train["y"], X_val, val["y"])

    # linear completeness: probe on h after projecting out all concept directions
    W_all = np.concatenate([W_s, W_d], axis=0) if len(probes) else W_s
    Hp_all_train = project_out(train["h"], W_all)
    Hp_all_val = project_out(val["h"], W_all)
    res["completeness"] = v2.residual_probe(Hp_all_train, train["y"], Hp_all_val, val["y"])
    res["n_discovered"] = int(len(probes))
    res["discovered_probe_auc"] = []
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    (args.out_dir / "v3.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_dir / 'v3.json'}", flush=True)


if __name__ == "__main__":
    main()
