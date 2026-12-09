r"""Evaluate the topic gate of a TC-CBM checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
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
    p.add_argument("--out", type=Path, default=Path("results/xcbm_analysis/tc_gate.json"))
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


@torch.no_grad()
def run(model, loader, device):
    gs, ys = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        gs.extend(out["gate"].argmax(dim=-1).cpu().tolist())
        ys.extend(batch["topic"].cpu().tolist())
    return np.array(ys), np.array(gs)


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
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    span_map = build_span_map([args.state_train, args.state_test])
    val_recs = [
        {
            "content": str(r["content"]),
            "label": int(r["toxic"]),
            "spans": span_map.get(str(r["content"]), []),
            "topic": r.get("topic", -100),
        }
        for r in val_rows
    ]
    val_loader = DataLoader(XDataset(val_recs, tok, 128), batch_size=16, shuffle=False, collate_fn=lambda b: collate(b, tok))
    vy, vg = run(model, val_loader, device)

    test_recs = [
        {
            "content": str(r["content"]),
            "label": int(r["toxic"]),
            "spans": span_map.get(str(r["content"]), []),
            "topic": r.get("topic", -100),
        }
        for r in load_json(args.test)
    ]
    test_loader = DataLoader(XDataset(test_recs, tok, 128), batch_size=16, shuffle=False, collate_fn=lambda b: collate(b, tok))
    ty, tg = run(model, test_loader, device)

    out: Dict[str, Any] = {}
    for name, y, g in [("val", vy, vg), ("test", ty, tg)]:
        m = y >= 0
        out[name] = {
            "n": int(m.sum()),
            "accuracy": float(accuracy_score(y[m], g[m])),
            "macro_f1": float(f1_score(y[m], g[m], average="macro")),
            "confusion": confusion_matrix(y[m], g[m]).tolist(),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
