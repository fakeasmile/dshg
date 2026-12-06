"""Stage 1b: clean span test on STATE-ToxiCN gold Target/Argument.

Frozen PLM probe trained on STATE train; deletion comparison on STATE test gold
spans. No LLM, no fine-tuning. PLM script: user runs it.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from plm_probe_edits import build_edits, encode_texts, load_encoder, read_json, write_jsonl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/state_edits"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def iter_pairs(rec: Dict[str, Any]) -> Iterator[Tuple[int, str, str]]:
    for k in range(1, 5):
        target = rec.get(f"Q{k} Target")
        argument = rec.get(f"Q{k} Argument")
        if target and argument:
            yield k, str(target).strip(), str(argument).strip()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = read_json(args.train)
    test = read_json(args.test)
    if args.limit and args.limit > 0:
        train = train[: args.limit]
        test = test[: args.limit]

    tokenizer, model, device = load_encoder(args.model_path)

    xtr = encode_texts(
        [r.get("content", "") for r in train],
        tokenizer, model, device, args.batch_size, args.max_length,
    )
    ytr = [int(r.get("sen_hate", 0)) for r in train]

    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", solver="lbfgs")
    clf.fit(xtr, ytr)

    xte = encode_texts(
        [r.get("content", "") for r in test],
        tokenizer, model, device, args.batch_size, args.max_length,
    )
    yte = [int(r.get("sen_hate", 0)) for r in test]
    prob = clf.predict_proba(xte)[:, 1]
    pred = (prob >= 0.5).astype(int)

    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "accuracy": float(accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro")),
        "auc": float(roc_auc_score(yte, prob)),
        "model_path": str(args.model_path),
        "max_length": args.max_length,
    }
    (args.out_dir / "probe_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metas: List[Dict[str, Any]] = []
    flat_texts: List[str] = []
    for rec in test:
        text = rec.get("content", "")
        label = int(rec.get("sen_hate", 0))
        seen = set()
        for q, target, argument in iter_pairs(rec):
            if not text or target not in text or argument not in text:
                continue
            if (target, argument) in seen:
                continue
            seen.add((target, argument))
            edits = build_edits(text, target, argument, args.seed + int(rec["id"]) * 10 + q)
            if edits is None:
                continue
            metas.append(
                {
                    "id": rec["id"],
                    "q": q,
                    "label": label,
                    "topic": rec.get("topic"),
                    "target": target,
                    "argument": argument,
                    "random_span": edits["random_span"],
                    "random_valid": edits["random_valid"],
                }
            )
            flat_texts.extend(
                [
                    edits["text"],
                    edits["predicate_deleted"],
                    edits["target_deleted"],
                    edits["random_deleted"],
                ]
            )

    if not metas:
        write_jsonl(args.out_dir / "edits_scores.jsonl", [])
        (args.out_dir / "edit_summary.json").write_text(
            json.dumps({"probe": metrics, "n_scored": 0, "by_label": {}}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("no valid gold span pairs; wrote empty scores")
        return

    xe = encode_texts(flat_texts, tokenizer, model, device, args.batch_size, args.max_length)
    pe = clf.predict_proba(xe)[:, 1]

    rows = []
    for i, m in enumerate(metas):
        p0, p1, p2, p3 = [float(x) for x in pe[i * 4: i * 4 + 4]]
        rows.append(
            {
                **m,
                "p_original": p0,
                "p_argument_deleted": p1,
                "p_target_deleted": p2,
                "p_random_deleted": p3,
                "delta_argument": p0 - p1,
                "delta_target": p0 - p2,
                "delta_random": p0 - p3,
            }
        )
    write_jsonl(args.out_dir / "edits_scores.jsonl", rows)

    summary: Dict[str, Any] = {"probe": metrics, "n_scored": len(rows), "by_label": {}}
    for label in (1, 0):
        sub = [r for r in rows if r["label"] == label]
        if not sub:
            continue
        summary["by_label"][str(label)] = {
            "n": len(sub),
            "random_valid": sum(bool(r["random_valid"]) for r in sub),
            "mean_delta_argument": round(statistics.mean(r["delta_argument"] for r in sub), 4),
            "mean_delta_target": round(statistics.mean(r["delta_target"] for r in sub), 4),
            "mean_delta_random": round(statistics.mean(r["delta_random"] for r in sub), 4),
            "median_delta_argument": round(statistics.median(r["delta_argument"] for r in sub), 4),
            "median_delta_target": round(statistics.median(r["delta_target"] for r in sub), 4),
            "median_delta_random": round(statistics.median(r["delta_random"] for r in sub), 4),
            "argument_gt_random_rate": round(
                sum(r["delta_argument"] > r["delta_random"] for r in sub) / len(sub), 4
            ),
            "target_gt_random_rate": round(
                sum(r["delta_target"] > r["delta_random"] for r in sub) / len(sub), 4
            ),
            "argument_gt_target_rate": round(
                sum(r["delta_argument"] > r["delta_target"] for r in sub) / len(sub), 4
            ),
        }

    (args.out_dir / "edit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
