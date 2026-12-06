"""Stage 2b: target-topic + residualized argument concepts on STATE-ToxiCN.

Fixes two problems from Stage 2a:
1. target concept uses 4-class topic only (no non-hate label leakage);
2. argument embedding is residualized against target embedding (ridge) before
   KMeans, so argument clusters are not just target/topic clusters.

PLM script: the user runs it. The assistant only writes/reviews it.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from plm_probe_edits import encode_texts, load_encoder, read_json, write_jsonl
from state_probe_edits import iter_pairs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/state_cbm_res"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n_clusters", type=int, default=12)
    p.add_argument("--ridge_alpha", type=float, default=10.0)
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
                out.append(
                    {
                        "id": rec["id"],
                        "q": q,
                        "label": int(rec.get("sen_hate", 0)),
                        "topic": str(rec.get("topic", "na")),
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


def topic_onehot(topics: List[str], classes: List[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(topics), len(classes)), dtype="float32")
    for i, t in enumerate(topics):
        out[i, idx.get(t, 0)] = 1.0
    return out


def cluster_terms(texts: List[str], labels: np.ndarray, k: int) -> Dict[str, List[str]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=20000)
    mat = vec.fit_transform(texts)
    names = vec.get_feature_names_out()
    out = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            out[str(c)] = []
            continue
        mean = np.asarray(mat[idx].mean(axis=0)).ravel()
        top = mean.argsort()[::-1][:8]
        out[str(c)] = [str(names[j]) for j in top]
    return out


def cluster_purity(labels: np.ndarray, topics: List[str], k: int) -> Dict[str, Any]:
    total = 0
    correct = 0
    per = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            per[str(c)] = {"n": 0}
            continue
        counts = Counter(topics[i] for i in idx)
        major, num = counts.most_common(1)[0]
        total += len(idx)
        correct += num
        per[str(c)] = {"n": len(idx), "major": major, "purity": round(num / len(idx), 4)}
    return {"weighted_purity": round(correct / total, 4) if total else 0.0, "per_cluster": per}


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

    ytr = [r["label"] for r in train]
    yte = [r["label"] for r in test]
    topics_tr = [r["topic"] for r in train]
    topics_te = [r["topic"] for r in test]

    # Target concept head: 4-class topic, no non-hate label proxy.
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.cluster import KMeans

    tclf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", solver="lbfgs")
    tclf.fit(xtr_t[concept_idx], [topics_tr[i] for i in concept_idx])
    topic_classes = [str(c) for c in tclf.classes_]
    tp_label = tclf.predict_proba(xtr_t[label_idx])
    tp_test = tclf.predict_proba(xte_t)

    # Argument residualization: remove target-predictable linear subspace.
    ridge = Ridge(alpha=args.ridge_alpha)
    ridge.fit(xtr_t[concept_idx], xtr_a[concept_idx])
    res_tr = xtr_a - ridge.predict(xtr_t)
    res_te = xte_a - ridge.predict(xte_t)

    k = min(args.n_clusters, len(concept_idx))
    km_raw = KMeans(n_clusters=k, random_state=args.seed, n_init=10).fit(xtr_a[concept_idx])
    km_res = KMeans(n_clusters=k, random_state=args.seed, n_init=10).fit(res_tr[concept_idx])

    ar_label = cluster_probs(km_raw, xtr_a[label_idx])
    ar_test = cluster_probs(km_raw, xte_a)
    rr_label = cluster_probs(km_res, res_tr[label_idx])
    rr_test = cluster_probs(km_res, res_te)

    # Gold topic target concepts: valid upper bound (topic is not the hate label).
    gp_label = topic_onehot([topics_tr[i] for i in label_idx], topic_classes)
    gp_test = topic_onehot(topics_te, topic_classes)

    feats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "target_topic": (tp_label, tp_test),
        "argument_raw_cluster": (ar_label, ar_test),
        "argument_residual_cluster": (rr_label, rr_test),
        "target_topic+argument_raw_cluster": (
            np.concatenate([tp_label, ar_label], axis=1),
            np.concatenate([tp_test, ar_test], axis=1),
        ),
        "target_topic+argument_residual_cluster": (
            np.concatenate([tp_label, rr_label], axis=1),
            np.concatenate([tp_test, rr_test], axis=1),
        ),
        "gold_topic+argument_residual_cluster": (
            np.concatenate([gp_label, rr_label], axis=1),
            np.concatenate([gp_test, rr_test], axis=1),
        ),
    }

    probs: Dict[str, np.ndarray] = {}
    scores: Dict[str, Dict[str, Any]] = {}
    for name, (xtr, xte) in feats.items():
        p = fit_head(xtr, [ytr[i] for i in label_idx], xte)
        probs[name] = p
        scores[name] = score(yte, p)
        print(f"{name}: macro_f1={scores[name]['macro_f1']:.4f} auc={scores[name]['auc']:.4f}")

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
        "ridge_alpha": args.ridge_alpha,
        "topic_classes": topic_classes,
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
                "topic": r["topic"],
                **{f"p_{name}": float(probs[name][i]) for name in feats},
                "p_full_text_same_split": float(full_prob_same[i]),
                "p_full_text_reference": float(full_prob[i]),
            }
        )
    write_jsonl(args.out_dir / "predictions.jsonl", rows)

    arg_texts = [train[i]["argument"] for i in concept_idx]
    terms_raw = cluster_terms(arg_texts, km_raw.labels_, k)
    terms_res = cluster_terms(arg_texts, km_res.labels_, k)
    (args.out_dir / "cluster_terms_raw.json").write_text(
        json.dumps(terms_raw, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "cluster_terms_residual.json").write_text(
        json.dumps(terms_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    topic_concept = [topics_tr[i] for i in concept_idx]
    purity = {
        "raw": cluster_purity(km_raw.labels_, topic_concept, k),
        "residual": cluster_purity(km_res.labels_, topic_concept, k),
    }
    (args.out_dir / "cluster_purity.json").write_text(
        json.dumps(purity, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# STATE target-topic + residual argument CBM",
        "",
        f"train={len(train)} concept={len(concept_idx)} label={len(label_idx)} test={len(test)} clusters={k}",
        "",
        "| head | n | acc | macro-F1 | AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in list(feats) + ["full_text_same_split", "full_text_reference"]:
        s = scores[name]
        lines.append(f"| {name} | {s['n']} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} | {s['auc']:.4f} |")
    lines += [
        "",
        f"cluster topic purity: raw={purity['raw']['weighted_purity']:.4f}, "
        f"residual={purity['residual']['weighted_purity']:.4f}",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
