"""Evaluate a trained TBC on another dataset (cross-domain test).

Usage:
    python scripts/tbc_xeval.py --ckpt results/tbc/ctx_K132_distill.pt \
        --data data/chsd/test.jsonl --out results/xdom/chsd_zeroshot.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from tbc_train import TBC, TBCData, collate, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--backbone", default="/root/autodl-tmp/models/chinese-roberta-wwm-ext")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer

    rows = read_jsonl(ROOT / args.data)
    y = np.array([int(r["label"]) for r in rows])
    tok = AutoTokenizer.from_pretrained(args.backbone)
    res = {}
    for ck in args.ckpt:
        cfg = json.load(open(ck.replace(".pt", ".json"), encoding="utf-8"))["config"]
        bb = AutoModel.from_pretrained(args.backbone)
        n_extra = 132 if cfg["extra"] == "llm132" else 0
        m = TBC(bb, cfg["mode"], cfg["K"], cfg["hidden"], n_extra, cfg["sigmoid"], cfg["k_sent"])
        m.pool = cfg.get("pool", "mean")
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        m.cuda().eval()
        ds = TBCData(rows, tok, None, max_len=cfg["max_len"])
        dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate)
        out = []
        with torch.no_grad():
            for b in dl:
                b = {k: v.cuda() for k, v in b.items()}
                logits, _ = m(b)
                out.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
        p = np.concatenate(out)
        res[Path(ck).stem] = {
            "n": int(len(y)),
            "macro_f1": float(f1_score(y, (p >= args.threshold).astype(int), average="macro")),
            "auc": float(roc_auc_score(y, p)),
            "pos_rate_pred": float((p >= args.threshold).mean()),
            "pos_rate_true": float(y.mean()),
        }
        print(Path(ck).stem, json.dumps(res[Path(ck).stem]), flush=True)
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("saved", out)


if __name__ == "__main__":
    main()
