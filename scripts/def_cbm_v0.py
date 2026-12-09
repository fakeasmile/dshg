"""Definition-as-head CBM, v0: taxonomy terms + fixed logical head.

The head has no parameters:
    P(toxic) = P(type=1) + P(type=2)
    P(hate)  = P(type=2)
so no label information can bypass the terms.

Terms: type (3), target (5 multi-label), expression (4); the latter two are
only defined when type == 2, so their losses are masked accordingly.

Usage:
    python scripts/def_cbm_v0.py --tag v0_rb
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
DATA = ROOT / "data" / "taxonomy"


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class DS(Dataset):
    def __init__(self, rows, tok, max_len=192):
        self.rows, self.tok, self.max_len = rows, tok, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.tok(r["text"], truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return {
            "input_ids": e["input_ids"].squeeze(0),
            "attention_mask": e["attention_mask"].squeeze(0),
            "type": torch.tensor(r["type"], dtype=torch.long),
            "target": torch.tensor(r["target"], dtype=torch.float32),
            "expression": torch.tensor(r["expression"], dtype=torch.long),
            "label": torch.tensor(r["label"], dtype=torch.long),
        }


class DefCBM(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        d = backbone.config.hidden_size
        self.backbone = backbone
        self.drop = nn.Dropout(0.1)
        self.type_head = nn.Linear(d, 3)
        self.target_head = nn.Linear(d, 5)
        self.expr_head = nn.Linear(d, 4)

    def forward(self, **b):
        h = self.backbone(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state[:, 0]
        h = self.drop(h)
        return {"type": self.type_head(h), "target": self.target_head(h), "expression": self.expr_head(h)}


def derive(out):
    p_type = torch.softmax(out["type"].float(), -1)
    p_toxic = p_type[:, 1] + p_type[:, 2]
    p_hate = p_type[:, 2]
    return p_toxic, p_hate, p_type


def evaluate(model, loader, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**b)
            p_toxic, p_hate, p_type = derive(out)
            rows.append({
                "p_toxic": p_toxic.cpu().numpy(),
                "p_hate": p_hate.cpu().numpy(),
                "p_type": p_type.cpu().numpy(),
                "p_target": torch.sigmoid(out["target"].float()).cpu().numpy(),
                "p_expr": torch.softmax(out["expression"].float(), -1).cpu().numpy(),
                "y": b["label"].cpu().numpy(),
                "type": b["type"].cpu().numpy(),
                "target": b["target"].cpu().numpy(),
                "expr": b["expression"].cpu().numpy(),
            })
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    y, ty = cat["y"], cat["type"]
    res = {
        "toxic_f1": float(f1_score(y, (cat["p_toxic"] >= 0.5).astype(int), average="macro")),
        "toxic_auc": float(roc_auc_score(y, cat["p_toxic"])),
        "hate_f1": float(f1_score((ty == 2).astype(int), (cat["p_hate"] >= 0.5).astype(int), average="macro")),
        "type_acc": float(((cat["p_type"].argmax(1)) == ty).mean()),
    }
    m = ty == 2
    if m.any():
        res["target_f1"] = float(f1_score(cat["target"][m], (cat["p_target"][m] >= 0.5).astype(int), average="micro"))
        res["expr_acc"] = float(((cat["p_expr"][m].argmax(1)) == cat["expr"][m]).mean())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/chinese-roberta-wwm-ext")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--out_dir", default="results/defcbm")
    args = ap.parse_args()

    torch.manual_seed(2026)
    np.random.seed(2026)
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    backbone = AutoModel.from_pretrained(args.model)
    model = DefCBM(backbone).to(device)
    head_ids = {id(p) for p in list(model.type_head.parameters()) + list(model.target_head.parameters()) + list(model.expr_head.parameters())}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": args.lr},
        {"params": [p for p in model.parameters() if id(p) in head_ids], "lr": args.head_lr},
    ], weight_decay=0.01)

    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in ("train", "val", "test")}
    dl = {s: DataLoader(DS(splits[s], tok), batch_size=args.bs, shuffle=(s == "train"), num_workers=0) for s in splits}

    best = (-1, 0, None)
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for b in tqdm(dl["train"], desc=f"{args.tag} ep{ep}", leave=False, mininterval=2.0, disable=None):
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**b)
            loss = nn.functional.cross_entropy(out["type"], b["type"])
            m = b["type"] == 2
            if m.any():
                loss = loss + 0.5 * nn.functional.binary_cross_entropy_with_logits(out["target"][m], b["target"][m])
                loss = loss + 0.5 * nn.functional.cross_entropy(out["expression"][m], b["expression"][m])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item()
        val = evaluate(model, dl["val"], device)
        print(f"{args.tag} ep{ep} loss {tot/len(dl['train']):.4f} " + " ".join(f"{k} {v:.4f}" for k, v in val.items()), flush=True)
        if val["toxic_f1"] > best[0]:
            best = (val["toxic_f1"], ep, {k: v.detach().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[2])
    val = evaluate(model, dl["val"], device)
    test = evaluate(model, dl["test"], device)
    out = {"config": vars(args), "best_epoch": best[1], "val": val, "test": test}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(args.out_dir) / f"{args.tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    torch.save(best[2], Path(args.out_dir) / f"{args.tag}.pt")
    print(f"{args.tag} BEST ep{best[1]} val toxic {val['toxic_f1']:.4f} test toxic {test['toxic_f1']:.4f} "
          f"type {test['type_acc']:.4f} target {test.get('target_f1', 0):.4f} expr {test.get('expr_acc', 0):.4f}", flush=True)


if __name__ == "__main__":
    main()
