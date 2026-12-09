r"""Analyze a trained X-CBM: leakage, intervention, and span grounding.

Runs on the validation split only.  The official test set is not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import extract_state_gold, merge_spans  # noqa: E402
from xcbm_stage1 import XDataset, XCBM, best_threshold, collate, load_json, metrics, split_train_val  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--state_train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--state_test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out", type=Path, default=Path("results/xcbm_analysis/analysis.json"))
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--uniform_gate", action="store_true")
    return p.parse_args()


def build_span_map(paths: List[Path]) -> Dict[str, List[Any]]:
    out: Dict[str, List[Any]] = {}
    for p in paths:
        if not p.exists():
            continue
        for r in load_json(p):
            text = str(r.get("content", ""))
            if not text:
                continue
            spans = extract_state_gold(r)
            out[text] = merge_spans(list(out.get(text, [])) + spans)
    return out


def probe_auc(X: np.ndarray, y: np.ndarray, seed: int = 0) -> Dict[str, float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
    return {"auc_mean": float(scores.mean()), "auc_std": float(scores.std())}


def probe_r2(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> Dict[str, float]:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    cv = KFold(5, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, Y, cv=cv, scoring="r2")
    return {"r2_mean": float(scores.mean()), "r2_std": float(scores.std())}


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cargs = ckpt["args"]
    tok = AutoTokenizer.from_pretrained(str(args.model_path))
    base = AutoModel.from_pretrained(str(args.model_path))
    model = XCBM(
        base,
        base.config.hidden_size,
        int(cargs["K"]),
        int(cargs["R"]),
        use_residual=not bool(cargs.get("no_residual", False)),
        evidence_only=bool(cargs.get("evidence_only", False)),
        topic_conditioned=bool(cargs.get("topic_conditioned", False)),
        topic_experts=bool(cargs.get("topic_experts", False)),
        uniform_subspaces=bool(cargs.get("uniform_subspaces", False)),
        n_subspaces=int(cargs.get("n_subspaces", 4)),
        n_heads=int(cargs.get("n_heads", 1)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if args.uniform_gate and hasattr(model, "topic_gate"):
        with torch.no_grad():
            model.topic_gate.weight.zero_()
            model.topic_gate.bias.zero_()
    print(f"loaded {args.ckpt} epoch={ckpt.get('epoch')} device={device}")

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    span_map = build_span_map([args.state_train, args.state_test])
    recs = []
    for r in val_rows:
        text = str(r["content"])
        recs.append({"content": text, "label": int(r["toxic"]), "spans": span_map.get(text, [])})
    loader = DataLoader(
        XDataset(recs, tok, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, tok),
        num_workers=0,
    )

    cs, rs, hs, ys = [], [], [], []
    p_full, p_c, p_r = [], [], []
    span_rec, span_prec = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        cs.append(out["c"].float().cpu().numpy())
        rs.append(out["r"].float().cpu().numpy())
        hs.append(out["h_cls"].float().cpu().numpy())
        ys.append(batch["labels"].cpu().numpy())
        p_full.extend(torch.softmax(out["logits"], -1)[:, 1].float().cpu().tolist())
        p_c.extend(torch.softmax(out["logits_c"], -1)[:, 1].float().cpu().tolist())
        p_r.extend(torch.softmax(out["logits_r"], -1)[:, 1].float().cpu().tolist())
        has = batch["has_span"] > 0.5
        if has.any():
            alpha = out["alpha"][has]
            mask = batch["span_mask"][has] > 0.5
            mass = (alpha * mask.float()).sum(1)
            rec = mass / mask.float().sum(1).clamp_min(1.0)
            prec = mass / alpha.sum(1).clamp_min(1e-8)
            span_rec.extend(rec.cpu().tolist())
            span_prec.extend(prec.cpu().tolist())

    c = np.concatenate(cs, axis=0)
    r = np.concatenate(rs, axis=0)
    h = np.concatenate(hs, axis=0)
    y = np.concatenate(ys, axis=0)
    thr, m_full = best_threshold(y.tolist(), p_full)
    _, m_c = best_threshold(y.tolist(), p_c)
    _, m_r = best_threshold(y.tolist(), p_r)

    results: Dict[str, Any] = {
        "n": int(len(y)),
        "threshold": thr,
        "full": m_full,
        "concept": m_c,
        "residual": m_r,
        "span_mass_recall": float(np.mean(span_rec)) if span_rec else 0.0,
        "span_mass_precision": float(np.mean(span_prec)) if span_prec else 0.0,
        "span_n": int(len(span_rec)),
        "leakage": {
            "c_to_y": probe_auc(c, y),
            "r_to_y": probe_auc(r, y),
            "h_to_y": probe_auc(h, y),
            "r_to_c": probe_r2(r, c),
            "h_to_c": probe_r2(h, c),
        },
    }

    # Donor intervention: replace c with a donor sample's c, keep r fixed.
    ct = torch.tensor(c, device=device)
    rt = torch.tensor(r, device=device)
    yt = torch.tensor(y, device=device)
    rng = np.random.default_rng(0)
    inter = {}
    for name, perm in [("identity", np.arange(len(y))), ("donor", rng.permutation(len(y))), ("random", None)]:
        if perm is None:
            c_use = torch.randn_like(ct)
        else:
            c_use = ct[torch.tensor(perm, device=device)]
        logits = model.f(c_use) + model.g(rt)
        pred = logits.argmax(dim=-1)
        if perm is None:
            donor_acc = float((pred == yt).float().mean().cpu())
        else:
            donor_acc = float((pred == yt[torch.tensor(perm, device=device)]).float().mean().cpu())
        orig_acc = float((pred == yt).float().mean().cpu())
        inter[name] = {"donor_acc": donor_acc, "orig_acc": orig_acc}
    results["intervention"] = inter
    results["concept_norm"] = float(np.linalg.norm(c, axis=1).mean())
    results["residual_norm"] = float(np.linalg.norm(r, axis=1).mean())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
