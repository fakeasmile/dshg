r"""Pilot: are TOXICN concepts bound to evidence spans or to context?

For every concept (132 adjectives scored by GLM-4-9B), we encode three views of
the same input with a frozen PLM and fit a linear probe:

  full     : the original sentence
  span     : only the STATE target/argument spans, concatenated
  context  : the sentence with the spans removed

If a concept is evidence-bound, the span view should predict it at least as well
as the context view.  A large positive ``rho_context - rho_span`` gap means the
concept is carried by out-of-evidence context, i.e. it cannot be bound to a span
and any intervention on it is not evidence-realizable.

We report Spearman rho (concept scores are continuous in [0,1]) and AUC after
binarising at 0.5 for concepts with enough positives.

Outputs ``results/binding_audit/concept_bindability.json``.

Run (local PLM is authorised):
    python scripts\audit_concept_binding.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import build_span_map  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
CONCEPT_TRAIN = Path(
    r"D:\fscbm\data\processed\TOXICN\glm-4-9b-chat\concept_train_glm-4-9b-chat_v2_3level.json"
)
ADJ_CSV = Path(r"D:\fscbm\data\raw\adjective\toxic_adjectives_v2.csv")
STATE_TRAIN = WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json"
STATE_TEST = WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json"
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--concept_train", type=Path, default=CONCEPT_TRAIN)
    p.add_argument("--adj_csv", type=Path, default=ADJ_CSV)
    p.add_argument("--state_train", type=Path, default=STATE_TRAIN)
    p.add_argument("--state_test", type=Path, default=STATE_TEST)
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--out", type=Path, default=WORKSPACE / "results" / "binding_audit" / "concept_bindability.json")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=0, help="debug: only first N samples")
    return p.parse_args()


def load_adjectives(path: Path) -> List[Dict[str, str]]:
    import csv

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_concepts(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for r in data:
        vec = r.get("concept")
        if not isinstance(vec, list) or len(vec) == 0:
            continue
        rows.append(
            {
                "content": str(r.get("content", "")),
                "toxic": int(r.get("toxic", 0)),
                "concept": np.asarray(vec, dtype=np.float32),
            }
        )
    return rows


def make_variants(text: str, spans: Sequence[Tuple[int, int]]) -> Tuple[str, str]:
    spans = sorted(spans)
    span_text = "，".join(text[s:e] for s, e in spans if e > s)
    parts: List[str] = []
    last = 0
    for s, e in spans:
        if s > last:
            parts.append(text[last:s])
        last = max(last, e)
    if last < len(text):
        parts.append(text[last:])
    context_text = "，".join(p for p in parts if p.strip())
    return span_text.strip(), context_text.strip()


@torch.no_grad()
def encode(
    texts: Sequence[str],
    tok: Any,
    model: Any,
    device: str,
    max_length: int,
    batch_size: int,
    desc: str,
) -> np.ndarray:
    chunks: List[np.ndarray] = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False, mininterval=2.0):
        batch = list(texts[i : i + batch_size])
        enc = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        hidden = model(**enc).last_hidden_state[:, 0, :]
        chunks.append(hidden.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def cv_predictions(X: np.ndarray, Y: np.ndarray, folds: int, alpha: float) -> np.ndarray:
    preds = np.zeros_like(Y, dtype=np.float32)
    kf = KFold(n_splits=folds, shuffle=True, random_state=2026)
    for tr, te in kf.split(X):
        reg = Ridge(alpha=alpha)
        reg.fit(X[tr], Y[tr])
        preds[te] = reg.predict(X[te]).astype(np.float32)
    return preds


def concept_metrics(Y: np.ndarray, P: np.ndarray) -> Dict[str, np.ndarray]:
    n_concepts = Y.shape[1]
    rho = np.zeros(n_concepts, dtype=np.float32)
    auc = np.full(n_concepts, np.nan, dtype=np.float32)
    n_pos = (Y >= 0.5).sum(axis=0).astype(np.int64)
    for j in range(n_concepts):
        if np.std(Y[:, j]) > 1e-8 and np.std(P[:, j]) > 1e-8:
            rho[j] = float(spearmanr(Y[:, j], P[:, j]).statistic)
        if n_pos[j] >= 30 and n_pos[j] <= len(Y) - 30:
            auc[j] = float(roc_auc_score((Y[:, j] >= 0.5).astype(int), P[:, j]))
    return {"rho": rho, "auc": auc, "n_pos": n_pos}


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = load_concepts(args.concept_train)
    if args.limit:
        rows = rows[: args.limit]
    span_map = build_span_map([args.state_train, args.state_test])

    kept: List[Dict[str, Any]] = []
    full_texts: List[str] = []
    span_texts: List[str] = []
    context_texts: List[str] = []
    skipped_no_span = 0
    skipped_short = 0
    for r in rows:
        spans = span_map.get(r["content"], [])
        if not spans:
            skipped_no_span += 1
            continue
        span_text, context_text = make_variants(r["content"], spans)
        if len(span_text) < 2 or len(context_text) < 2:
            skipped_short += 1
            continue
        kept.append(r)
        full_texts.append(r["content"])
        span_texts.append(span_text)
        context_texts.append(context_text)

    if not kept:
        raise SystemExit("no samples with spans; check STATE mapping")

    Y = np.stack([r["concept"] for r in kept], axis=0)
    print(
        f"kept={len(kept)} skipped_no_span={skipped_no_span} skipped_short={skipped_short} "
        f"concepts={Y.shape[1]} pos_rate={float((Y >= 0.5).mean()):.4f}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(str(args.plm))
    model = AutoModel.from_pretrained(str(args.plm)).to(device).eval()

    X_full = encode(full_texts, tok, model, device, args.max_length, args.batch_size, "full")
    X_span = encode(span_texts, tok, model, device, args.max_length, args.batch_size, "span")
    X_context = encode(context_texts, tok, model, device, args.max_length, args.batch_size, "context")

    views = {"full": X_full, "span": X_span, "context": X_context}
    metrics: Dict[str, Dict[str, np.ndarray]] = {}
    for name, X in views.items():
        print(f"probing {name} ...", flush=True)
        P = cv_predictions(X, Y, args.folds, args.alpha)
        metrics[name] = concept_metrics(Y, P)

    adjectives = load_adjectives(args.adj_csv)
    per_concept: List[Dict[str, Any]] = []
    for j in range(Y.shape[1]):
        meta = adjectives[j] if j < len(adjectives) else {}
        per_concept.append(
            {
                "idx": j,
                "adjective": meta.get("adjective", ""),
                "chinese": meta.get("chinese", ""),
                "n_pos": int(metrics["full"]["n_pos"][j]),
                "rho_full": float(metrics["full"]["rho"][j]),
                "rho_span": float(metrics["span"]["rho"][j]),
                "rho_context": float(metrics["context"]["rho"][j]),
                "auc_full": None if np.isnan(metrics["full"]["auc"][j]) else float(metrics["full"]["auc"][j]),
                "auc_span": None if np.isnan(metrics["span"]["auc"][j]) else float(metrics["span"]["auc"][j]),
                "auc_context": None if np.isnan(metrics["context"]["auc"][j]) else float(metrics["context"]["auc"][j]),
                "delta_rho_span_minus_context": float(metrics["span"]["rho"][j] - metrics["context"]["rho"][j]),
            }
        )

    deltas = np.asarray([c["delta_rho_span_minus_context"] for c in per_concept])
    bindable = int((deltas > 0).sum())
    summary = {
        "n_samples": len(kept),
        "n_concepts": int(Y.shape[1]),
        "concept_pos_rate": float((Y >= 0.5).mean()),
        "n_span_bound": bindable,
        "n_context_bound": int((deltas <= 0).sum()),
        "mean_delta_rho": float(deltas.mean()),
        "median_delta_rho": float(np.median(deltas)),
        "mean_rho_full": float(np.mean(metrics["full"]["rho"])),
        "mean_rho_span": float(np.mean(metrics["span"]["rho"])),
        "mean_rho_context": float(np.mean(metrics["context"]["rho"])),
        "mean_auc_span": float(np.nanmean(metrics["span"]["auc"])),
        "mean_auc_context": float(np.nanmean(metrics["context"]["auc"])),
        "note": "rho_span > rho_context means the concept is better predicted from evidence than from context",
    }

    out = {
        "config": {
            "plm": str(args.plm),
            "max_length": args.max_length,
            "folds": args.folds,
            "ridge_alpha": args.alpha,
            "concept_train": str(args.concept_train),
        },
        "summary": summary,
        "per_concept": per_concept,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
