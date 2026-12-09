"""Evaluate a TBC checkpoint with a threshold selected on val (never on test).

Usage:
    python scripts/tbc_eval.py --ckpt results/tbc/iso_sup.pt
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


def best_threshold(y, p, lo=0.2, hi=0.8, steps=121):
    grid = np.linspace(lo, hi, steps)
    f1s = [f1_score(y, (p >= t).astype(int), average="macro") for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--backbone", default="/root/autodl-tmp/models/chinese-roberta-wwm-ext")
    ap.add_argument("--out", default="results/tbc/eval_tuned.json")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.backbone)
    z = np.load(ROOT / "data" / "glm132.npz")
    rows = {s: read_jsonl(ROOT / "data" / "llm_classification" / f"{s}.jsonl") for s in ("val", "test")}
    res = {}
    for ck in args.ckpt:
        cfg = json.load(open(ck.replace(".pt", ".json"), encoding="utf-8"))["config"]
        bb = AutoModel.from_pretrained(args.backbone)
        n_extra = 132 if cfg["extra"] == "llm132" else 0
        m = TBC(bb, cfg["mode"], cfg["K"], cfg["hidden"], n_extra, cfg["sigmoid"], cfg["k_sent"])
        m.pool = cfg.get("pool", "mean")
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        m.cuda().eval()
        ps = {}
        for s in ("val", "test"):
            ds = TBCData(rows[s], tok, z[f"{s}_x"] if n_extra else None, max_len=cfg["max_len"])
            dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate)
            out = []
            with torch.no_grad():
                for b in dl:
                    b = {k: v.cuda() for k, v in b.items()}
                    logits, _ = m(b)
                    out.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
            ps[s] = np.concatenate(out)
        yv = np.array([r["label"] for r in rows["val"]])
        yt = np.array([r["label"] for r in rows["test"]])
        t, f1v = best_threshold(yv, ps["val"])
        res[Path(ck).stem] = {
            "threshold": t,
            "val_f1_tuned": f1v,
            "val_f1_05": float(f1_score(yv, (ps["val"] >= 0.5).astype(int), average="macro")),
            "test_f1_tuned": float(f1_score(yt, (ps["test"] >= t).astype(int), average="macro")),
            "test_f1_05": float(f1_score(yt, (ps["test"] >= 0.5).astype(int), average="macro")),
            "test_auc": float(roc_auc_score(yt, ps["test"])),
        }
        print(Path(ck).stem, json.dumps(res[Path(ck).stem]), flush=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
