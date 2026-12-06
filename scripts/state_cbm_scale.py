"""Stage 2c: do frozen ScAle scalars improve typed CBM concept features?

Loads v2 per-head scalars (trained on ToxiCN), applies them to a frozen PLM,
extracts STATE target/argument/full features with and without scaling, and
reruns the target-topic + residual-argument CBM under the same split.

PLM script: the user runs it. The assistant only writes/reviews it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from plm_probe_edits import encode_texts, load_encoder
from plm_scale_probe_v2 import register_attn, register_mlp
from state_cbm_residual import (
    cluster_probs,
    collect_pairs,
    fit_head,
    score,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--scalars", type=Path, default=Path("results/scale_probe_v2/scalars.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/state_cbm_scale"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n_clusters", type=int, default=12)
    p.add_argument("--ridge_alpha", type=float, default=10.0)
    p.add_argument("--concept_frac", type=float, default=0.6)
    p.add_argument("--label_frac", type=float, default=0.2)
    p.add_argument("--s_max", type=float, default=10.0)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def encode_with_optional_scales(
    backbone,
    tokenizer,
    device: str,
    texts_t: List[str],
    texts_a: List[str],
    texts_full: List[str],
    batch_size: int,
    max_length: int,
    u_attn: Optional[torch.Tensor] = None,
    u_mlp: Optional[torch.Tensor] = None,
    s_max: float = 10.0,
):
    handles = []
    if u_attn is not None:
        handles += register_attn(backbone, u_attn, s_max)
    if u_mlp is not None:
        handles += register_mlp(backbone, u_mlp, s_max)
    try:
        xt = encode_texts(texts_t, tokenizer, backbone, device, batch_size, max_length)
        xa = encode_texts(texts_a, tokenizer, backbone, device, batch_size, max_length)
        xf = encode_texts(texts_full, tokenizer, backbone, device, batch_size, max_length)
    finally:
        for h in handles:
            h.remove()
    return xt, xa, xf


def run_condition(
    xtr_t: np.ndarray,
    xtr_a: np.ndarray,
    xtr_full: np.ndarray,
    xte_t: np.ndarray,
    xte_a: np.ndarray,
    xte_full: np.ndarray,
    ytr: List[int],
    yte: List[int],
    topics_tr: List[str],
    topics_te: List[str],
    concept_idx: np.ndarray,
    label_idx: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression, Ridge

    tclf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", solver="lbfgs")
    tclf.fit(xtr_t[concept_idx], [topics_tr[i] for i in concept_idx])
    tp_label = tclf.predict_proba(xtr_t[label_idx])
    tp_test = tclf.predict_proba(xte_t)

    ridge = Ridge(alpha=args.ridge_alpha).fit(xtr_t[concept_idx], xtr_a[concept_idx])
    res_tr = xtr_a - ridge.predict(xtr_t)
    res_te = xte_a - ridge.predict(xte_t)

    k = min(args.n_clusters, len(concept_idx))
    km = KMeans(n_clusters=k, random_state=args.seed, n_init=10).fit(res_tr[concept_idx])
    rr_label = cluster_probs(km, res_tr[label_idx])
    rr_test = cluster_probs(km, res_te)

    feats = {
        "target_topic": (tp_label, tp_test),
        "argument_residual_cluster": (rr_label, rr_test),
        "target_topic+argument_residual_cluster": (
            np.concatenate([tp_label, rr_label], axis=1),
            np.concatenate([tp_test, rr_test], axis=1),
        ),
    }

    scores: Dict[str, Any] = {}
    for name, (xtr, xte) in feats.items():
        p = fit_head(xtr, [ytr[i] for i in label_idx], xte)
        scores[name] = score(yte, p)

    full_same = fit_head(xtr_full[label_idx], [ytr[i] for i in label_idx], xte_full)
    scores["full_text_same_split"] = score(yte, full_same)
    return {"scores": scores, "topic_classes": [str(c) for c in tclf.classes_], "n_clusters": k}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = collect_pairs(json.loads(args.train.read_text(encoding="utf-8")))
    test = collect_pairs(json.loads(args.test.read_text(encoding="utf-8")))
    if args.limit and args.limit > 0:
        train = train[: args.limit]
        test = test[: args.limit]
    if not train or not test:
        raise SystemExit("no valid STATE target/argument pairs")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(train))
    n_concept = max(1, int(len(train) * args.concept_frac))
    n_label = max(1, int(len(train) * args.label_frac))
    concept_idx = perm[:n_concept]
    label_idx = perm[n_concept: n_concept + n_label]
    if len(label_idx) == 0:
        raise SystemExit("label split is empty")

    scalars = json.loads(args.scalars.read_text(encoding="utf-8"))
    tokenizer, backbone, device = load_encoder(args.model_path)
    u_attn = torch.tensor(scalars["attn_u"], device=device, dtype=torch.float32)
    u_mlp = torch.tensor(scalars["mlp_u"], device=device, dtype=torch.float32)

    texts_t_tr = [r["target"] for r in train]
    texts_a_tr = [r["argument"] for r in train]
    texts_full_tr = [r["text"] for r in train]
    texts_t_te = [r["target"] for r in test]
    texts_a_te = [r["argument"] for r in test]
    texts_full_te = [r["text"] for r in test]

    ytr = [r["label"] for r in train]
    yte = [r["label"] for r in test]
    topics_tr = [r["topic"] for r in train]
    topics_te = [r["topic"] for r in test]

    out: Dict[str, Any] = {}
    for name, use_scale in (("no_scale", False), ("scale", True)):
        print(f"encoding {name} ...")
        xtr_t, xtr_a, xtr_full = encode_with_optional_scales(
            backbone, tokenizer, device, texts_t_tr, texts_a_tr, texts_full_tr,
            args.batch_size, args.max_length,
            u_attn if use_scale else None,
            u_mlp if use_scale else None,
            args.s_max,
        )
        xte_t, xte_a, xte_full = encode_with_optional_scales(
            backbone, tokenizer, device, texts_t_te, texts_a_te, texts_full_te,
            args.batch_size, args.max_length,
            u_attn if use_scale else None,
            u_mlp if use_scale else None,
            args.s_max,
        )
        out[name] = run_condition(
            xtr_t, xtr_a, xtr_full, xte_t, xte_a, xte_full,
            ytr, yte, topics_tr, topics_te, concept_idx, label_idx, args,
        )

    deltas = {}
    for key in out["no_scale"]["scores"]:
        deltas[key] = {
            "delta_macro_f1": out["scale"]["scores"][key]["macro_f1"] - out["no_scale"]["scores"][key]["macro_f1"],
            "delta_auc": out["scale"]["scores"][key]["auc"] - out["no_scale"]["scores"][key]["auc"],
        }

    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "n_concept": len(concept_idx),
        "n_label": len(label_idx),
        "n_clusters": out["no_scale"]["n_clusters"],
        "scalars": str(args.scalars),
        "conditions": out,
        "deltas": deltas,
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# STATE typed CBM: no-scale vs frozen ScAle",
        "",
        f"train={len(train)} test={len(test)} concept={len(concept_idx)} label={len(label_idx)} clusters={out['no_scale']['n_clusters']}",
        "",
        "| score | no_scale F1 | scale F1 | ΔF1 | no_scale AUC | scale AUC | ΔAUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in out["no_scale"]["scores"]:
        n = out["no_scale"]["scores"][key]
        s = out["scale"]["scores"][key]
        d = deltas[key]
        lines.append(
            f"| {key} | {n['macro_f1']:.4f} | {s['macro_f1']:.4f} | {d['delta_macro_f1']:+.4f} | "
            f"{n['auc']:.4f} | {s['auc']:.4f} | {d['delta_auc']:+.4f} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(deltas, ensure_ascii=False, indent=2))
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
