r"""Oracle-topic evaluation for TC-CBM: is the gate the bottleneck?"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import XDataset, XCBM, build_span_map, collate, load_json, split_train_val  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("results/xcbm_tc/K128_R64/best.pt"))
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/TOXICN/test.json"))
    p.add_argument("--state_train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--state_test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out", type=Path, default=Path("results/xcbm_analysis/tc_oracle.json"))
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--uniform_gate", action="store_true")
    p.add_argument("--save_dir", type=Path, default=None)
    return p.parse_args()


@torch.no_grad()
def infer(model, loader, device, use_override=True):
    ys, ps = [], []
    for batch in loader:
        topic = batch["topic"].to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, topic_override=topic if use_override else None)
        ps.extend(torch.softmax(out["logits_c"], -1)[:, 1].cpu().tolist())
        ys.extend(batch["labels"].cpu().tolist())
    return np.array(ys), np.array(ps)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    cargs = ck["args"]
    tok = AutoTokenizer.from_pretrained(str(args.model_path))
    base = AutoModel.from_pretrained(str(args.model_path))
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
    if args.uniform_gate and hasattr(model, "topic_gate"):
        with torch.no_grad():
            model.topic_gate.weight.zero_()
            model.topic_gate.bias.zero_()

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    span_map = build_span_map([args.state_train, args.state_test])

    def recs(items):
        return [
            {
                "content": str(r["content"]),
                "label": int(r["toxic"]),
                "spans": span_map.get(str(r["content"]), []),
                "topic": r.get("topic", -100),
            }
            for r in items
        ]

    val_recs = recs(val_rows)
    test_recs = recs(load_json(args.test))
    val_loader = DataLoader(XDataset(val_recs, tok, 128), batch_size=16, shuffle=False, collate_fn=lambda b: collate(b, tok))
    test_loader = DataLoader(XDataset(test_recs, tok, 128), batch_size=16, shuffle=False, collate_fn=lambda b: collate(b, tok))
    vy, vp = infer(model, val_loader, device, use_override=not args.uniform_gate)
    ty, tp = infer(model, test_loader, device, use_override=not args.uniform_gate)
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for name, recs_, y_, p_ in [("val", val_recs, vy, vp), ("test", test_recs, ty, tp)]:
            with open(args.save_dir / f"{name}_predictions.jsonl", "w", encoding="utf-8") as f:
                for r, yy, pp in zip(recs_, y_, p_):
                    f.write(json.dumps({"content": r["content"], "label": int(yy), "prob": float(pp)}, ensure_ascii=False) + "\n")
    best = (-1.0, 0.5)
    for th in np.linspace(0.2, 0.8, 121):
        f = f1_score(vy, (vp >= th).astype(int), average="macro")
        if f > best[0]:
            best = (float(f), float(th))
    vf, th = best
    out: Dict[str, Any] = {
        "val_f1": vf,
        "threshold": th,
        "test_f1": float(f1_score(ty, (tp >= th).astype(int), average="macro")),
        "test_acc": float(accuracy_score(ty, (tp >= th).astype(int))),
        "test_auc": float(roc_auc_score(ty, tp)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
