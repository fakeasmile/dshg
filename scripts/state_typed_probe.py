"""Stage 1c: does target+argument add information over target-only?

Frozen PLM features on STATE-ToxiCN gold Target/Argument spans.
Compares full text, target-only, argument-only, target+argument, and an
explicit target*argument interaction. Paired test set, bootstrap CIs.

PLM script: the user runs it. The assistant only writes/reviews it.
"""
from __future__ import annotations

import argparse
import json
import statistics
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
    p.add_argument("--out_dir", type=Path, default=Path("results/state_typed"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bootstrap", type=int, default=1000)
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
                        "topic": rec.get("topic"),
                        "text": text,
                        "target": target,
                        "argument": argument,
                    }
                )
                break
    return out


def fit_predict(xtr: np.ndarray, ytr: List[int], xte: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", solver="lbfgs"),
    )
    clf.fit(xtr, ytr)
    return clf.predict_proba(xte)[:, 1]


def metrics(y: List[int], prob: np.ndarray) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    pred = (prob >= 0.5).astype(int)
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "auc": float(roc_auc_score(y, prob)),
    }


def bootstrap_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    from sklearn.metrics import f1_score, roc_auc_score

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        f1a = f1_score(yy, (pa[idx] >= 0.5).astype(int), average="macro")
        f1b = f1_score(yy, (pb[idx] >= 0.5).astype(int), average="macro")
        aua = roc_auc_score(yy, pa[idx])
        aub = roc_auc_score(yy, pb[idx])
        diffs.append((f1a - f1b, aua - aub))
    if not diffs:
        return {"n": 0}
    d = np.asarray(diffs)
    return {
        "n": len(diffs),
        "delta_f1_mean": float(d[:, 0].mean()),
        "delta_f1_ci95": [float(np.percentile(d[:, 0], 2.5)), float(np.percentile(d[:, 0], 97.5))],
        "delta_f1_p_le0": float((d[:, 0] <= 0).mean()),
        "delta_auc_mean": float(d[:, 1].mean()),
        "delta_auc_ci95": [float(np.percentile(d[:, 1], 2.5)), float(np.percentile(d[:, 1], 97.5))],
        "delta_auc_p_le0": float((d[:, 1] <= 0).mean()),
    }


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

    tokenizer, model, device = load_encoder(args.model_path)

    def enc(texts: List[str]) -> np.ndarray:
        return encode_texts(texts, tokenizer, model, device, args.batch_size, args.max_length)

    xtr_full = enc([r["text"] for r in train])
    xtr_t = enc([r["target"] for r in train])
    xtr_a = enc([r["argument"] for r in train])
    xte_full = enc([r["text"] for r in test])
    xte_t = enc([r["target"] for r in test])
    xte_a = enc([r["argument"] for r in test])

    ytr = [r["label"] for r in train]
    yte = np.asarray([r["label"] for r in test])

    feats = {
        "full": (xtr_full, xte_full),
        "target": (xtr_t, xte_t),
        "argument": (xtr_a, xte_a),
        "target_argument": (
            np.concatenate([xtr_t, xtr_a], axis=1),
            np.concatenate([xte_t, xte_a], axis=1),
        ),
        "target_argument_interaction": (
            np.concatenate([xtr_t, xtr_a, xtr_t * xtr_a], axis=1),
            np.concatenate([xte_t, xte_a, xte_t * xte_a], axis=1),
        ),
        "full_target_argument": (
            np.concatenate([xtr_full, xtr_t, xtr_a], axis=1),
            np.concatenate([xte_full, xte_t, xte_a], axis=1),
        ),
    }

    probs: Dict[str, np.ndarray] = {}
    scores: Dict[str, Dict[str, Any]] = {}
    for name, (xtr, xte) in feats.items():
        prob = fit_predict(xtr, ytr, xte)
        probs[name] = prob
        scores[name] = metrics(yte.tolist(), prob)
        print(f"{name}: macro_f1={scores[name]['macro_f1']:.4f} auc={scores[name]['auc']:.4f}")

    bootstrap = {
        "target_argument_vs_target": bootstrap_diff(yte, probs["target_argument"], probs["target"], args.bootstrap, args.seed),
        "interaction_vs_target_argument": bootstrap_diff(
            yte, probs["target_argument_interaction"], probs["target_argument"], args.bootstrap, args.seed + 1
        ),
        "full_target_argument_vs_full": bootstrap_diff(
            yte, probs["full_target_argument"], probs["full"], args.bootstrap, args.seed + 2
        ),
    }

    (args.out_dir / "metrics.json").write_text(
        json.dumps({"n_train": len(train), "n_test": len(test), "scores": scores, "bootstrap": bootstrap},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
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
            }
        )
    write_jsonl(args.out_dir / "predictions.jsonl", rows)

    lines = [
        "# STATE typed probe",
        "",
        f"train={len(train)} test={len(test)}",
        "",
        "| feature | n | acc | macro-F1 | AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in scores.items():
        lines.append(f"| {name} | {s['n']} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} | {s['auc']:.4f} |")
    lines += ["", "| comparison | ΔF1 mean [95% CI] | p(Δ≤0) | ΔAUC mean [95% CI] | p(Δ≤0) |", "|---|---|---|---|---|"]
    labels = {
        "target_argument_vs_target": "target+argument vs target",
        "interaction_vs_target_argument": "target*argument vs target+argument",
        "full_target_argument_vs_full": "full+target+argument vs full",
    }
    for key, b in bootstrap.items():
        if b.get("n", 0) == 0:
            lines.append(f"| {labels[key]} | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {labels[key]} | {b['delta_f1_mean']:+.4f} "
            f"[{b['delta_f1_ci95'][0]:+.4f}, {b['delta_f1_ci95'][1]:+.4f}] | {b['delta_f1_p_le0']:.3f} | "
            f"{b['delta_auc_mean']:+.4f} [{b['delta_auc_ci95'][0]:+.4f}, {b['delta_auc_ci95'][1]:+.4f}] | "
            f"{b['delta_auc_p_le0']:.3f} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
