"""Stage 1: frozen-PLM probe + deterministic span-deletion test.

No LLM, no fine-tuning. Trains a logistic probe on task labels only, then
compares label-probability drops when deleting predicate / target / random span.

PLM script: the user runs it. The assistant only writes/reviews it.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/TOXICN/test.json"))
    p.add_argument("--samples", type=Path, default=Path("results/diag/samples.jsonl"))
    p.add_argument("--extractions", type=Path, default=Path("results/diag/extractions_v3.jsonl"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/plm_edits"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_edits(text: str, target: str, predicate: str, seed: int) -> Optional[Dict[str, Any]]:
    """Delete predicate, target, and a same-length random non-overlapping span."""
    if not text or not target or not predicate:
        return None
    ti = text.find(target)
    pi = text.find(predicate)
    if ti < 0 or pi < 0:
        return None
    te, pe = ti + len(target), pi + len(predicate)
    if max(ti, pi) < min(te, pe):
        return None

    pred_del = text[:pi] + text[pe:]
    target_del = text[:ti] + text[te:]

    span_len = len(predicate)
    candidates = []
    if span_len <= len(text):
        for start in range(0, len(text) - span_len + 1):
            end = start + span_len
            if max(start, ti) < min(end, te):
                continue
            if max(start, pi) < min(end, pe):
                continue
            candidates.append((start, end))

    rng = random.Random(seed)
    if candidates:
        start, end = rng.choice(candidates)
        random_span = text[start:end]
        random_del = text[:start] + text[end:]
        random_valid = True
    else:
        random_span = ""
        random_del = text
        random_valid = False

    return {
        "text": text,
        "target": target,
        "predicate": predicate,
        "predicate_deleted": pred_del,
        "target_deleted": target_del,
        "random_deleted": random_del,
        "random_span": random_span,
        "random_valid": random_valid,
    }


def load_encoder(model_path: Path):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=False)
    model = AutoModel.from_pretrained(str(model_path), trust_remote_code=False)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device


def encode_texts(texts: List[str], tokenizer, model, device: str, batch_size: int, max_length: int):
    import numpy as np
    import torch
    from tqdm import tqdm

    out = []
    starts = range(0, len(texts), batch_size)
    pbar = tqdm(starts, desc="encode", unit="batch", leave=False, mininterval=1.0, disable=None)
    for i in pbar:
        batch = texts[i: i + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            hidden = model(**enc).last_hidden_state[:, 0, :]
        out.append(hidden.float().cpu().numpy())
    if not out:
        return np.zeros((0, 1), dtype="float32")
    return np.concatenate(out, axis=0)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = read_json(args.train)
    test = read_json(args.test)
    samples = read_jsonl(args.samples)
    extractions = {r["id"]: r for r in read_jsonl(args.extractions)}
    diag_ids = {r["id"] for r in samples}

    train_rows = [(i, r) for i, r in enumerate(train) if i not in diag_ids]
    test_rows = list(enumerate(test))
    if args.limit and args.limit > 0:
        train_rows = train_rows[: args.limit]
        test_rows = test_rows[: args.limit]

    tokenizer, model, device = load_encoder(args.model_path)

    xtr = encode_texts(
        [r.get("content", "") for _, r in train_rows],
        tokenizer, model, device, args.batch_size, args.max_length,
    )
    ytr = [int(r.get("toxic", 0)) for _, r in train_rows]

    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", solver="lbfgs")
    clf.fit(xtr, ytr)

    xte = encode_texts(
        [r.get("content", "") for _, r in test_rows],
        tokenizer, model, device, args.batch_size, args.max_length,
    )
    yte = [int(r.get("toxic", 0)) for _, r in test_rows]
    prob = clf.predict_proba(xte)[:, 1]
    pred = (prob >= 0.5).astype(int)

    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    metrics = {
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "accuracy": float(accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro")),
        "auc": float(roc_auc_score(yte, prob)),
        "model_path": str(args.model_path),
        "max_length": args.max_length,
    }
    (args.out_dir / "probe_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    import joblib

    joblib.dump(clf, args.out_dir / "probe.joblib")

    metas: List[Dict[str, Any]] = []
    flat_texts: List[str] = []
    for s in samples:
        e = extractions.get(s["id"])
        if not e:
            continue
        target, pred = e.get("target"), e.get("predicate")
        text = s.get("text", "")
        if not target or not pred or target not in text or pred not in text:
            continue
        edits = build_edits(text, target, pred, args.seed + int(s["id"]))
        if edits is None:
            continue
        metas.append(
            {
                "id": s["id"],
                "label": int(s.get("label", 0)),
                "topic": s.get("topic"),
                "target": target,
                "predicate": pred,
                "random_span": edits["random_span"],
                "random_valid": edits["random_valid"],
            }
        )
        flat_texts.extend(
            [edits["text"], edits["predicate_deleted"], edits["target_deleted"], edits["random_deleted"]]
        )

    if not metas:
        write_jsonl(args.out_dir / "edits_scores.jsonl", [])
        (args.out_dir / "edit_summary.json").write_text(
            json.dumps({"probe": metrics, "n_scored": 0, "by_label": {}}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("no valid target/predicate pairs; wrote empty scores")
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
                "p_predicate_deleted": p1,
                "p_target_deleted": p2,
                "p_random_deleted": p3,
                "delta_predicate": p0 - p1,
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
            "mean_delta_predicate": round(statistics.mean(r["delta_predicate"] for r in sub), 4),
            "mean_delta_target": round(statistics.mean(r["delta_target"] for r in sub), 4),
            "mean_delta_random": round(statistics.mean(r["delta_random"] for r in sub), 4),
            "median_delta_predicate": round(statistics.median(r["delta_predicate"] for r in sub), 4),
            "median_delta_target": round(statistics.median(r["delta_target"] for r in sub), 4),
            "median_delta_random": round(statistics.median(r["delta_random"] for r in sub), 4),
            "pred_gt_random_rate": round(
                sum(r["delta_predicate"] > r["delta_random"] for r in sub) / len(sub), 4
            ),
            "target_gt_random_rate": round(
                sum(r["delta_target"] > r["delta_random"] for r in sub) / len(sub), 4
            ),
            "pred_gt_target_rate": round(
                sum(r["delta_predicate"] > r["delta_target"] for r in sub) / len(sub), 4
            ),
        }

    (args.out_dir / "edit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
