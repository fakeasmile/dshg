"""P0: black-box reference on the TOXICN 8,640/960 split.

Fine-tunes Chinese RoBERTa (base or large) with a linear head and reports
val/test Macro-F1.  This is the ceiling any concept bottleneck is measured
against; it is also the teacher for later distillation.

Usage:
    python scripts/p0_blackbox.py --model D:\models\chinese-roberta-wwm-ext --tag base
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "llm_classification"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class DS(Dataset):
    def __init__(self, rows, tok, max_len=160):
        self.rows = rows
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        enc = self.tok(r["text"], truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()}, int(r["label"])


class Clf(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(backbone.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, **kwargs):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = out[:, 0]
        return self.head(self.drop(pooled))


def run_eval(model, loader, device):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for batch, y in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
            ys.append(y.numpy())
    p = np.concatenate(probs)
    y = np.concatenate(ys)
    return {
        "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
        "auc": float(roc_auc_score(y, p)),
        "acc": float(((p >= 0.5) == y).mean()),
        "n": int(len(y)),
    }, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\models\chinese-roberta-wwm-ext")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (ROOT / "results" / "p0").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    backbone = AutoModel.from_pretrained(args.model)
    model = Clf(backbone).to(device)

    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in ("train", "val", "test")}
    loaders = {s: DataLoader(DS(rows, tok, args.max_len), batch_size=args.bs, shuffle=(s == "train"), num_workers=0)
               for s, rows in splits.items()}

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loaders["train"]) * args.epochs
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1, total_iters=total)
    best = {"macro_f1": -1}
    hist = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch, y in tqdm(loaders["train"], desc=f"ep{epoch}", leave=False, mininterval=2.0):
            batch = {k: v.to(device) for k, v in batch.items()}
            y = y.to(device)
            logits = model(**batch)
            loss = nn.functional.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        val, _ = run_eval(model, loaders["val"], device)
        hist.append({"epoch": epoch, "train_loss": running / len(loaders["train"]), "val": val})
        print(f"epoch {epoch} loss {running / len(loaders['train']):.4f} val F1 {val['macro_f1']:.4f} AUC {val['auc']:.4f}")
        if val["macro_f1"] > best["macro_f1"]:
            best = {**val, "epoch": epoch}
            torch.save(model.state_dict(), ROOT / "results" / "p0" / f"blackbox_{args.tag}.pt")

    model.load_state_dict(torch.load(ROOT / "results" / "p0" / f"blackbox_{args.tag}.pt"))
    test, _ = run_eval(model, loaders["test"], device)
    out = {"config": vars(args), "best_val": best, "test": test, "history": hist}
    path = ROOT / "results" / "p0" / f"blackbox_{args.tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("best val", best)
    print("test", test)
    print("saved", path)


if __name__ == "__main__":
    main()
