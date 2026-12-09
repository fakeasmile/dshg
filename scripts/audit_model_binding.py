r"""Pilot: does the trained CBM actually read its evidence?

We take the GR-MSCB checkpoint and evaluate the same examples under three views:

  full     : the original sentence
  span     : only the STATE target/argument spans, concatenated
  context  : the sentence with the spans removed

A bound model should keep its prediction under ``span`` and lose it under
``context``.  The opposite pattern (context keeps the label, span does not) is a
direct binding failure: the model's decision is carried by out-of-evidence text.

Outputs ``results/binding_audit/model_binding.json`` and per-view predictions.

Run (local PLM is authorised):
    python scripts\audit_model_binding.py --ckpt results\xcbm_tc\K128_R64\best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import XCBM, XDataset, build_span_map, collate, load_json, split_train_val  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=WORKSPACE / "results" / "xcbm_tc" / "K128_R64" / "best.pt")
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--state_train", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json")
    p.add_argument("--state_test", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json")
    p.add_argument("--plm", type=Path, default=Path(r"D:\models\chinese-roberta-wwm-ext"))
    p.add_argument("--out", type=Path, default=WORKSPACE / "results" / "binding_audit" / "model_binding.json")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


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
def infer(model: Any, loader: DataLoader, device: str) -> Tuple[np.ndarray, np.ndarray, float]:
    ys: List[int] = []
    ps: List[float] = []
    ents: List[np.ndarray] = []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="infer"):
        topic = batch["topic"].to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        # uniform inference: zero the topic gate so the four subspaces are averaged
        if hasattr(model, "topic_gate"):
            model.topic_gate.weight.zero_()
            model.topic_gate.bias.zero_()
        out = model(**batch, topic_override=topic)
        ps.extend(torch.softmax(out["logits_c"], -1)[:, 1].cpu().tolist())
        ys.extend(batch["labels"].cpu().tolist())
        a = out["alpha"].cpu().numpy()
        ents.append((-(np.clip(a, 1e-8, 1) * np.log(np.clip(a, 1e-8, 1))).sum(axis=1)))
    return np.asarray(ys), np.asarray(ps), float(np.concatenate(ents).mean())


def common_items(items: List[Dict[str, Any]], span_map: Dict[str, List[Tuple[int, int]]]):
    """Keep only samples that have a usable span view AND a usable context view."""
    out = []
    for r in items:
        text = str(r["content"])
        spans = span_map.get(text, [])
        if not spans:
            continue
        span_text, context_text = make_variants(text, spans)
        if len(span_text) < 2 or len(context_text) < 2:
            continue
        out.append((r, span_text, context_text))
    return out


def build_records(common, variant: str):
    recs = []
    for r, span_text, context_text in common:
        if variant == "full":
            content = str(r["content"])
        elif variant == "span":
            content = span_text
        elif variant == "context":
            content = context_text
        else:
            raise ValueError(variant)
        recs.append({"content": content, "label": int(r["toxic"]), "spans": [], "topic": r.get("topic", -100)})
    return recs


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (p >= threshold).astype(int)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan"),
        "pos_rate": float(pred.mean()),
        "mean_prob": float(p.mean()),
    }


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu")
    cargs = ck["args"]
    tok = AutoTokenizer.from_pretrained(str(args.plm))
    base = AutoModel.from_pretrained(str(args.plm))
    model = XCBM(
        base,
        base.config.hidden_size,
        int(cargs["K"]),
        int(cargs["R"]),
        use_residual=False,
        topic_conditioned=bool(cargs.get("topic_conditioned", False)),
        topic_experts=bool(cargs.get("topic_experts", False)),
        n_heads=int(cargs.get("n_heads", 1)),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    span_map = build_span_map([args.state_train, args.state_test])

    results: Dict[str, Any] = {"config": {"ckpt": str(args.ckpt), "val_n": len(val_rows)}}
    common = common_items(val_rows, span_map)
    results["config"]["n_common"] = len(common)
    preds_by_view: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for variant in ["full", "span", "context"]:
        recs = build_records(common, variant)
        loader = DataLoader(
            XDataset(recs, tok, args.max_length),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=lambda b: collate(b, tok),
        )
        y, p, alpha_entropy = infer(model, loader, device)
        preds_by_view[variant] = (y, p)
        results[variant] = metrics(y, np.asarray(p), 0.5)
        results[variant]["n_with_spans"] = len(recs)
        # mean entropy of the evidence attention over tokens
        results[variant]["alpha_entropy"] = float(alpha_entropy)
        print(variant, json.dumps(results[variant], ensure_ascii=False), flush=True)

    # paired comparisons on the intersection (all views share the same kept set
    # only if every sample has both span and context text; recompute masks)
    n = min(len(preds_by_view["full"][0]), len(preds_by_view["span"][0]), len(preds_by_view["context"][0]))
    y = preds_by_view["full"][0][:n]
    p_full = preds_by_view["full"][1][:n]
    p_span = preds_by_view["span"][1][:n]
    p_ctx = preds_by_view["context"][1][:n]
    results["paired"] = {
        "n": int(n),
        "full_vs_span_agreement": float(((p_full >= 0.5) == (p_span >= 0.5)).mean()),
        "full_vs_context_agreement": float(((p_full >= 0.5) == (p_ctx >= 0.5)).mean()),
        "span_vs_context_agreement": float(((p_span >= 0.5) == (p_ctx >= 0.5)).mean()),
        "accuracy_full": float(((p_full >= 0.5) == y).mean()),
        "accuracy_span": float(((p_span >= 0.5) == y).mean()),
        "accuracy_context": float(((p_ctx >= 0.5) == y).mean()),
    }
    results["paired"]["binding_gap"] = (
        results["paired"]["accuracy_context"] - results["paired"]["accuracy_span"]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
