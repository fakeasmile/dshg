# -*- coding: utf-8 -*-
"""Qwen3-4B + LoRA: 5-dim TOXICN target detector.

Trains a multi-label head on the last-token hidden state, tunes per-label
thresholds on val, reports test micro/macro F1, and exports probabilities.

Run:
  python scripts/target_lora.py --model /root/autodl-tmp/Qwen3-4B-Instruct --data data/act/target_pilot.jsonl --out results/target_lora
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception as e:
    print("peft missing:", e)
    sys.exit(1)

N = 5


class DS(Dataset):
    def __init__(self, rows, tok, max_len=256):
        self.rows, self.tok, self.max_len = rows, tok, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.tok(r["text"], truncation=True, max_length=self.max_len, return_tensors="pt")
        return {"input_ids": e["input_ids"][0], "attention_mask": e["attention_mask"][0],
                "y": torch.tensor(r["target"], dtype=torch.float)}


def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids, attn = [], []
    for b in batch:
        n = len(b["input_ids"])
        ids.append(torch.cat([b["input_ids"], torch.full((L - n,), pad_id, dtype=b["input_ids"].dtype)]))
        attn.append(torch.cat([b["attention_mask"], torch.zeros(L - n, dtype=b["attention_mask"].dtype)]))
    return {"input_ids": torch.stack(ids), "attention_mask": torch.stack(attn),
            "y": torch.stack([b["y"] for b in batch])}


class Head(nn.Module):
    def __init__(self, h, n):
        super().__init__()
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(h, n)

    def forward(self, x):
        return self.fc(self.drop(x))


def build(model_name, r=8, alpha=16, target_modules="q_proj,v_proj"):
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto",
                                                trust_remote_code=True)
    base.config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    tm = [m.strip() for m in target_modules.split(",") if m.strip()]
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=tm, lora_dropout=0.05,
                     bias="none", task_type=TaskType.FEATURE_EXTRACTION)
    return get_peft_model(base, cfg)


def last_hidden(model, ids, attn):
    out = model(input_ids=ids, attention_mask=attn, output_hidden_states=True)
    h = out.hidden_states[-1]
    idx = attn.sum(1) - 1
    return h[torch.arange(h.size(0), device=h.device), idx]


def load_split(path, split):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r for r in rows if r["split"] == split]


@torch.no_grad()
def predict(model, head, dl, dev):
    model.eval(); head.eval(); out = []
    for b in tqdm(dl, leave=False, mininterval=30.0, desc="pred"):
        ids, attn = b["input_ids"].to(dev), b["attention_mask"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = head(last_hidden(model, ids, attn))
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/act/target_pilot.jsonl")
    ap.add_argument("--out", default="results/target_lora")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--target_modules", default="q_proj,v_proj")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr, va, te = load_split(args.data, "train"), load_split(args.data, "val"), load_split(args.data, "test")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dl_tr = DataLoader(DS(tr, tok, args.max_len), batch_size=args.bs, shuffle=True,
                       collate_fn=lambda b: collate(b, tok.pad_token_id))
    dl_va = DataLoader(DS(va, tok, args.max_len), batch_size=16, shuffle=False,
                       collate_fn=lambda b: collate(b, tok.pad_token_id))
    dl_te = DataLoader(DS(te, tok, args.max_len), batch_size=16, shuffle=False,
                       collate_fn=lambda b: collate(b, tok.pad_token_id))

    Y = np.array([r["target"] for r in tr], dtype=np.float32)
    pos = Y.sum(0); neg = len(Y) - pos
    pw = np.clip(neg / np.maximum(pos, 1.0), 1.0, 20.0)
    print("pos_weight", pw, flush=True)

    model = build(args.model, args.r, args.alpha, args.target_modules)
    head = Head(model.config.hidden_size, N).to(next(model.parameters()).device)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=next(model.parameters()).device))

    for ep in range(args.epochs):
        model.train(); head.train(); run = 0
        for b in tqdm(dl_tr, leave=False, mininterval=30.0, desc=f"ep{ep}"):
            ids, attn, y = b["input_ids"].to(dev), b["attention_mask"].to(dev), b["y"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(last_hidden(model, ids, attn))
            loss = bce(logits.float(), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            run += loss.item()
        print(f"ep{ep} loss {run/max(1,len(dl_tr)):.4f}", flush=True)

    P_tr, P_va, P_te = predict(model, head, dl_tr, dev), predict(model, head, dl_va, dev), predict(model, head, dl_te, dev)
    Yva = np.array([r["target"] for r in va]); Yte = np.array([r["target"] for r in te])
    ths = []
    for j in range(N):
        best = (0.0, 0.5)
        for t in np.arange(0.1, 0.9, 0.01):
            f = f1_score(Yva[:, j], (P_va[:, j] >= t).astype(int))
            if f > best[0]:
                best = (f, t)
        ths.append(best[1])
    pred = np.stack([(P_te[:, j] >= ths[j]).astype(int) for j in range(N)], 1)
    micro = f1_score(Yte, pred, average="micro")
    macro = f1_score(Yte, pred, average="macro")
    per = [float(f1_score(Yte[:, j], pred[:, j])) for j in range(N)]
    ap = [float(average_precision_score(Yte[:, j], P_te[:, j])) for j in range(N)]
    out = {"thresholds": [float(t) for t in ths], "micro_f1": float(micro), "macro_f1": float(macro),
           "per_label_f1": per, "per_label_ap": ap, "n": len(te)}
    print(json.dumps(out, ensure_ascii=False, indent=1))

    model.save_pretrained(args.out)
    torch.save(head.state_dict(), os.path.join(args.out, "head.pt"))
    np.savez(os.path.join(args.out, "probs.npz"),
             probs_tr=P_tr, probs_va=P_va, probs_te=P_te,
             texts_tr=np.array([r["text"] for r in tr]), texts_va=np.array([r["text"] for r in va]),
             texts_te=np.array([r["text"] for r in te]))
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
