"""Train the support-bound concept layer on cached Qwen3-4B features.

The backbone is frozen; only the concept bank and the linear head are trained,
so a full sweep takes seconds per epoch.

Modes:
    iso   clause concepts read one isolated clause (exact support)
    glo   sentence concepts only (no support: reads the whole text)

Usage:
    python scripts/tbc_cached.py --feats data/qwen3_feats.npz --mode iso --K 256 --k_sent 132
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MAX_CLAUSES = 6


def load_feats(path: Path, split: str):
    z = np.load(path)
    full = torch.tensor(z[f"{split}_full"], dtype=torch.float32)
    clause = torch.tensor(z[f"{split}_clause"], dtype=torch.float32)
    count = torch.tensor(z[f"{split}_count"], dtype=torch.long)
    y = torch.tensor(z[f"{split}_label"], dtype=torch.long)
    n, d = full.shape
    out = torch.zeros(n, MAX_CLAUSES, d)
    mask = torch.zeros(n, MAX_CLAUSES, dtype=torch.bool)
    p = 0
    for i in range(n):
        c = int(count[i])
        out[i, :c] = clause[p:p + c]
        mask[i, :c] = True
        p += c
    return {"full": full, "clause": out, "mask": mask, "y": y}


class Bank(nn.Module):
    def __init__(self, d, k, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, k))

    def forward(self, x):
        return self.net(x)


class Model(nn.Module):
    def __init__(self, d, k_sent, k_clause, hidden=512, dropout=0.1):
        super().__init__()
        self.bs = Bank(d, k_sent, hidden, dropout) if k_sent else None
        self.bc = Bank(d, k_clause, hidden, dropout) if k_clause else None
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(k_sent + k_clause, 2)

    def forward(self, b):
        parts = []
        if self.bs is not None:
            parts.append(torch.sigmoid(self.bs(b["full"])))
        if self.bc is not None:
            v = self.bc(b["clause"])
            v = v.masked_fill(~b["mask"].unsqueeze(-1), -1e9).max(1).values
            parts.append(torch.sigmoid(v))
        c = torch.cat(parts, dim=1)
        return self.head(self.drop(c)), c


@torch.no_grad()
def predict(model, d, bs=512):
    model.eval()
    ps = []
    for i in range(0, d["y"].size(0), bs):
        b = {k: v[i:i + bs] for k, v in d.items() if k != "y"}
        logits, _ = model(b)
        ps.append(torch.softmax(logits.float(), -1)[:, 1])
    return torch.cat(ps).numpy()


def metrics(p, y):
    return {"macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
            "auc": float(roc_auc_score(y, p)),
            "acc": float(((p >= 0.5) == y).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="data/qwen3_feats.npz")
    ap.add_argument("--glm", default="data/glm132.npz")
    ap.add_argument("--mode", choices=["iso", "glo"], default="iso")
    ap.add_argument("--k_sent", type=int, default=132)
    ap.add_argument("--K", type=int, default=388)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--concept_w", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_dir", default="results/tbc_qwen")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    d = {s: load_feats(Path(args.feats), s) for s in ("train", "val", "test")}
    g = np.load(ROOT / args.glm)
    for s in d:
        d[s]["glm"] = torch.tensor(g[f"{s}_x"], dtype=torch.float32)

    k_clause = args.K - args.k_sent if args.mode == "iso" else 0
    k_sent = args.k_sent if args.mode != "iso" else args.k_sent
    if args.mode == "glo":
        k_sent = args.K
    model = Model(d["train"]["full"].size(1), k_sent, k_clause, args.hidden, args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    tag = args.tag or f"{args.mode}_K{args.K}_s{args.seed}"
    best = (-1, 0, None)
    hist = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(d["train"]["y"].size(0))
        for i in range(0, perm.numel(), args.bs):
            idx = perm[i:i + args.bs]
            b = {k: v[idx] for k, v in d["train"].items() if k != "y"}
            logits, c = model(b)
            loss = nn.functional.cross_entropy(logits, d["train"]["y"][idx])
            if args.k_sent:
                loss = loss + args.concept_w * nn.functional.binary_cross_entropy(
                    c[:, :args.k_sent].clamp(1e-6, 1 - 1e-6), b["glm"].clamp(0, 1))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        pv = predict(model, d["val"])
        v = metrics(pv, d["val"]["y"].numpy())
        hist.append({"epoch": ep, "val": v})
        if v["macro_f1"] > best[0]:
            best = (v["macro_f1"], ep, {k: t.clone() for k, t in model.state_dict().items()})
        elif ep - best[1] >= args.patience:
            break
    model.load_state_dict(best[2])
    pv = predict(model, d["val"]); pt = predict(model, d["test"])
    out = {"config": vars(args), "tag": tag, "best_epoch": best[1],
           "val": metrics(pv, d["val"]["y"].numpy()), "test": metrics(pt, d["test"]["y"].numpy()),
           "history": hist, "seconds": time.time() - t0}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(args.out_dir) / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    torch.save(best[2], Path(args.out_dir) / f"{tag}.pt")
    print(f"{tag} ep{best[1]} val {out['val']['macro_f1']:.4f} test {out['test']['macro_f1']:.4f} "
          f"AUC {out['test']['auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
