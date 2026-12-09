r"""Stratified binding audit: does the evidence-only view hurt implicit toxicity?

TOXICN labels each toxic sample with an expression type (1=explicit, 2=implicit,
3=narrative; 0=non-toxic).  Binding predicts a specific pattern:

  * explicit toxicity is carried by the evidence span -> span-only accuracy ~ full
  * implicit toxicity needs context -> span-only accuracy drops

If that pattern holds, binding and completeness are in tension exactly where the
theory says they should be.

Run:
    python scripts\audit_stratified.py --kind vanilla
    python scripts\audit_stratified.py --kind xcbm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_vanilla_binding import TextDataset, make_collate, make_variants  # noqa: E402
from train_vanilla_cbm import VanillaCBM  # noqa: E402
from xcbm_stage1 import XCBM, XDataset, build_span_map, collate, load_json, split_train_val  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["vanilla", "xcbm"], required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--state_train", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json")
    p.add_argument("--state_test", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json")
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--out", type=Path, default=WORKSPACE / "results" / "binding_audit" / "stratified.json")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=64)
    return p.parse_args()


def common_items(rows, span_map):
    out = []
    for r in rows:
        text = str(r["content"])
        spans = span_map.get(text, [])
        if not spans:
            continue
        st, ct = make_variants(text, spans)
        if len(st) < 2 or len(ct) < 2:
            continue
        out.append((r, st, ct))
    return out


@torch.no_grad()
def infer_vanilla(model, texts, tok, device, max_length, batch_size):
    ds = TextDataset(texts, tok, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tok))
    ps = []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="infer"):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        ps.extend(torch.softmax(out["logits"], -1)[:, 1].cpu().tolist())
    return np.asarray(ps)


@torch.no_grad()
def infer_xcbm(model, recs, tok, device, max_length, batch_size):
    loader = DataLoader(
        XDataset(recs, tok, max_length),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, tok),
    )
    ps = []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="infer"):
        topic = batch["topic"].to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        if hasattr(model, "topic_gate"):
            model.topic_gate.weight.zero_()
            model.topic_gate.bias.zero_()
        out = model(**batch, topic_override=topic)
        ps.extend(torch.softmax(out["logits_c"], -1)[:, 1].cpu().tolist())
    return np.asarray(ps)


def group_metrics(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> Dict[str, Any]:
    out = {}
    for g in sorted(set(int(v) for v in groups)):
        mask = groups == g
        yy, pp = y[mask], p[mask]
        if len(yy) == 0:
            continue
        pred = (pp >= 0.5).astype(int)
        out[str(g)] = {
            "n": int(mask.sum()),
            "accuracy": float(accuracy_score(yy, pred)),
            "macro_f1": float(f1_score(yy, pred, average="macro")) if len(set(yy.tolist())) > 1 else float("nan"),
            "auc": float(roc_auc_score(yy, pp)) if len(set(yy.tolist())) > 1 else float("nan"),
            "pos_rate": float(yy.mean()),
            "mean_prob": float(pp.mean()),
        }
    return out


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(args.plm))
    base = AutoModel.from_pretrained(str(args.plm))

    default_ckpt = (
        WORKSPACE / "results" / "vanilla_cbm" / "best.pt"
        if args.kind == "vanilla"
        else WORKSPACE / "results" / "xcbm_tc" / "K128_R64" / "best.pt"
    )
    ckpt = args.ckpt or default_ckpt
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if args.kind == "vanilla":
        model = VanillaCBM(base, base.config.hidden_size, n_concepts=132).to(device)
        model.load_state_dict(ck["model"])
    else:
        cargs = ck["args"]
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
    common = common_items(val_rows, span_map)
    y = np.asarray([int(r["toxic"]) for r, _, _ in common])
    groups = np.asarray([int(r.get("expression", 0)) for r, _, _ in common])
    print(f"{args.kind}: n={len(common)} groups={dict(zip(*np.unique(groups, return_counts=True)))}", flush=True)

    texts = {
        "full": [str(r["content"]) for r, _, _ in common],
        "span": [st for _, st, _ in common],
        "context": [ct for _, _, ct in common],
    }
    result: Dict[str, Any] = {"kind": args.kind, "ckpt": str(ckpt), "n": len(common)}
    for name, t in texts.items():
        if args.kind == "vanilla":
            p = infer_vanilla(model, t, tok, device, args.max_length, args.batch_size)
        else:
            recs = [
                {
                    "content": content,
                    "label": int(r["toxic"]),
                    "spans": [],
                    "topic": r.get("topic", -100),
                }
                for (r, _, _), content in zip(common, t)
            ]
            p = infer_xcbm(model, recs, tok, device, args.max_length, args.batch_size)
        result[name] = group_metrics(y, p, groups)
        print(name, json.dumps(result[name], ensure_ascii=False), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
