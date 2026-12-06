"""Stage 2a: gold-span Typed Additive CBM upper bound on STATE-ToxiCN.

Target concept group: multi-label P(base group | target span), 6 base groups.
Argument concept group: soft KMeans cluster probabilities of argument span.
Label head: logistic regression on the concatenated concept vector only.

Uses gold spans (upper bound), no LLM, no fine-tuning.
PLM script: the user runs it. The assistant only writes/reviews it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from plm_probe_edits import encode_texts, load_encoder, read_json, write_jsonl
from state_probe_edits import iter_pairs

BASE_GROUPS = ["LGBTQ", "Racism", "Region", "Sexism", "others", "non-hate"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/state_cbm"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n_clusters", type=int, default=12)
    p.add_argument("--concept_frac", type=float, default=0.6)
    p.add_argument("--label_frac", type=float, default=0.2)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def collect_pairs(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for rec in rows:
        text = rec.get("content", "")
        for q, target, argument in iter_pairs(rec):
            if text and target in text and argument in text:
                group = rec.get(f"Q{q} Group") or rec.get("Q1 Group") or "non-hate"
                out.append(
                    {
                        "id": rec["id"],
                        "q": q,
                        "label": int(rec.get("sen_hate", 0)),
                        "group": str(group),
                        "topic": rec.get("topic"),
                        "text": text,
                        "target": target,
                        "argument": argument,
                    }
                )
                break
    return out


def score(y: List[int], prob: np.ndarray) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    pred = (prob >= 0.5).astype(int)
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "auc": float(roc_auc_score(y, prob)),
    }


def fit_head(xtr: np.ndarray, ytr: List[int], xte: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", solver="lbfgs")
    clf.fit(xtr, ytr)
    return clf.predict_proba(xte)[:, 1]


def cluster_probs(km, x: np.ndarray) -> np.ndarray:
    dist = km.transform(x)
    scale = float(np.median(dist))
    if scale <= 0:
        scale = 1.0
    logits = -dist / scale
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def group_matrix(groups: List[str]) -> np.ndarray:
    out = np.zeros((len(groups), len(BASE_GROUPS)), dtype="float32")
    for i, g in enumerate(groups):
        parts = {p.strip() for p in str(g).split(",") if p.strip()}
        for j, base in enumerate(BASE_GROUPS):
            if base in parts:
                out[i, j] = 1.0
    return out


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = collect_pairs(read_json(args.train))
    test = collect_pairs(read_json(args.test))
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

    tokenizer, model, device = load_encoder(args.model_path)

    def enc(texts: List[str]) -> np.ndarray:
        return encode_texts(texts, tokenizer, model, device, args.batch_size, args.max_length)

    xtr_t = enc([r["target"] for r in train])
    xtr_a = enc([r["argument"] for r in train])
    xtr_full = enc([r["text"] for r in train])
    xte_t = enc([r["target"] for r in test])
    xte_a = enc([r["argument"] for r in test])
    xte_full = enc([r["text"] for r in test])

    groups = [r["group"] for r in train]
    ytr = [r["label"] for r in train]
    yte = [r["label"] for r in test]

    # Target concept head: multi-label P(base group | target span)
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    tclf = OneVsRestClassifier(
        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", solver="lbfgs"),
        n_jobs=1,
    )
    tclf.fit(xtr_t[concept_idx], group_matrix([groups[i] for i in concept_idx]))
    tp_label = tclf.predict_proba(xtr_t[label_idx])
    tp_test = tclf.predict_proba(xte_t)

    # Argument concept head: soft KMeans clusters of argument span
    from sklearn.cluster import KMeans

    k = min(args.n_clusters, len(concept_idx))
    km = KMeans(n_clusters=k, random_state=args.seed, n_init=10)
    km.fit(xtr_a[concept_idx])
    ap_label = cluster_probs(km, xtr_a[label_idx])
    ap_test = cluster_probs(km, xte_a)

    # Gold group target concepts (upper-upper bound), multi-label
    gp_label = group_matrix([groups[i] for i in label_idx])
    gp_test = group_matrix([r["group"] for r in test])

    feats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "target_group": (tp_label, tp_test),
        "argument_cluster": (ap_label, ap_test),
        "target_group+argument_cluster": (
            np.concatenate([tp_label, ap_label], axis=1),
            np.concatenate([tp_test, ap_test], axis=1),
        ),
        "gold_group+argument_cluster": (
            np.concatenate([gp_label, ap_label], axis=1),
            np.concatenate([gp_test, ap_test], axis=1),
        ),
    }

    probs: Dict[str, np.ndarray] = {}
    scores: Dict[str, Dict[str, Any]] = {}
    for name, (xtr, xte) in feats.items():
        p = fit_head(xtr, [ytr[i] for i in label_idx], xte)
        probs[name] = p
        scores[name] = score(yte, p)
        print(f"{name}: macro_f1={scores[name]['macro_f1']:.4f} auc={scores[name]['auc']:.4f}")

    # Full-text references: same label split (fair) and all train (context).
    full_prob_same = fit_head(xtr_full[label_idx], [ytr[i] for i in label_idx], xte_full)
    scores["full_text_same_split"] = score(yte, full_prob_same)
    full_prob = fit_head(xtr_full, ytr, xte_full)
    scores["full_text_reference"] = score(yte, full_prob)

    metrics = {
        "n_train": len(train),
        "n_concept": len(concept_idx),
        "n_label": len(label_idx),
        "n_test": len(test),
        "n_clusters": k,
        "group_classes": BASE_GROUPS,
        "scores": scores,
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = []
    for i, r in enumerate(test):
        rows.append(
            {
                "id": r["id"],
                "q": r["q"],
                "label": r["label"],
                "group": r["group"],
                "topic": r["topic"],
                **{f"p_{name}": float(probs[name][i]) for name in feats},
                "p_full_text_reference": float(full_prob[i]),
            }
        )
    write_jsonl(args.out_dir / "predictions.jsonl", rows)

    # Cluster top char n-grams for later LLM naming.
    from sklearn.feature_extraction.text import TfidfVectorizer

    arg_texts = [train[i]["argument"] for i in concept_idx]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=20000)
    mat = vec.fit_transform(arg_texts)
    names = vec.get_feature_names_out()
    labels = km.labels_
    cluster_terms = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            cluster_terms[str(c)] = []
            continue
        mean = np.asarray(mat[idx].mean(axis=0)).ravel()
        top = mean.argsort()[::-1][:8]
        cluster_terms[str(c)] = [str(names[j]) for j in top]
    (args.out_dir / "cluster_terms.json").write_text(
        json.dumps(cluster_terms, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# STATE Typed Additive CBM (gold spans)",
        "",
        f"train={len(train)} concept={len(concept_idx)} label={len(label_idx)} test={len(test)} clusters={k}",
        "",
        "| head | n | acc | macro-F1 | AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in list(feats) + ["full_text_same_split", "full_text_reference"]:
        s = scores[name]
        lines.append(f"| {name} | {s['n']} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} | {s['auc']:.4f} |")
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
