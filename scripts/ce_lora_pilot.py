# -*- coding: utf-8 -*-
"""CE-LoRA pilot: 2 concept experts + 1 free expert vs a shared-encoder CBM.

Modes
  expert --target insult|group|toxic   train one LoRA expert + linear head
  shared                               train one LoRA with 3 heads (2 concepts + label)
  eval                                 load adapters, compute concept/cross AUC, label ACC/F1, deletion

Data: data/act/ce_lora_pilot.jsonl with text, insult, group, toxic, split.
Model: Qwen3-4B-Instruct (LoRA r=8 on q_proj/v_proj).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
except Exception as e:  # pragma: no cover
    print("peft missing:", e)
    sys.exit(1)

TARGETS = ["insult", "group", "toxic"]


class DS(Dataset):
    def __init__(self, rows, tok, max_len=256):
        self.rows, self.tok, self.max_len = rows, tok, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.tok(r["text"], truncation=True, max_length=self.max_len, return_tensors="pt")
        return {"input_ids": e["input_ids"][0], "attention_mask": e["attention_mask"][0],
                "labels": torch.tensor([float(r[t]) for t in TARGETS])}


def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids, attn = [], []
    for b in batch:
        n = len(b["input_ids"])
        ids.append(torch.cat([b["input_ids"], torch.full((L - n,), pad_id, dtype=b["input_ids"].dtype)]))
        attn.append(torch.cat([b["attention_mask"], torch.zeros(L - n, dtype=b["attention_mask"].dtype)]))
    return {"input_ids": torch.stack(ids), "attention_mask": torch.stack(attn),
            "labels": torch.stack([b["labels"] for b in batch])}


class Head(nn.Module):
    def __init__(self, h, n):
        super().__init__()
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(h, n)

    def forward(self, x):
        return self.fc(self.drop(x))


def last_hidden(model, ids, attn):
    out = model(input_ids=ids, attention_mask=attn, output_hidden_states=True)
    h = out.hidden_states[-1]
    idx = attn.sum(1) - 1
    return h[torch.arange(h.size(0), device=h.device), idx]


def build(model_name):
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto",
                                                trust_remote_code=True)
    base.config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
                     bias="none", task_type=TaskType.FEATURE_EXTRACTION)
    return get_peft_model(base, cfg)


def load_split(path, split):
    raw = open(path, encoding="utf-8").read().strip()
    if raw.startswith("["):
        rows = json.loads(raw)
    else:
        rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    return [r for r in rows if r["split"] == split]


def train(args):
    rows = load_split(args.data, "train")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dl = DataLoader(DS(rows, tok, args.max_len), batch_size=args.bs, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    model = build(args.model)
    dev = next(model.parameters()).device
    h = model.config.hidden_size
    n_out = 1 if args.mode == "expert" else 3
    head = Head(h, n_out).to(dev)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    model.train()
    for epoch in range(args.epochs):
        run = 0.0
        for b in tqdm(dl, leave=False, mininterval=30.0, desc=f"epoch {epoch}"):
            ids, attn, y = b["input_ids"].to(model.device), b["attention_mask"].to(model.device), b["labels"].to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(last_hidden(model, ids, attn))
            if args.mode == "expert":
                loss = F.binary_cross_entropy_with_logits(logits[:, 0], y[:, TARGETS.index(args.target)])
            else:
                loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            run += loss.item()
        print(f"epoch {epoch} loss {run/max(1,len(dl)):.4f}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    torch.save(head.state_dict(), os.path.join(args.out, "head.pt"))
    print("saved", args.out)


@torch.no_grad()
def predict_dir(args, adapter_dir, rows, tok, n_out):
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto",
                                                trust_remote_code=True)
    model = PeftModel.from_pretrained(base, adapter_dir)
    dev = next(model.parameters()).device
    head = Head(model.config.hidden_size, n_out).to(dev)
    head.load_state_dict(torch.load(os.path.join(adapter_dir, "head.pt"), map_location="cpu"))
    head.eval(); model.eval()
    dl = DataLoader(DS(rows, tok, args.max_len), batch_size=32, shuffle=False,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    out = []
    for b in tqdm(dl, leave=False, mininterval=30.0, desc=os.path.basename(adapter_dir)):
        ids, attn = b["input_ids"].to(model.device), b["attention_mask"].to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = head(last_hidden(model, ids, attn))
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out, 0)


def evaluate(args):
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    va, te = load_split(args.data, "val"), load_split(args.data, "test")
    yv = np.array([[r[t] for t in TARGETS] for r in va])
    yt = np.array([[r[t] for t in TARGETS] for r in te])

    root = args.root
    Pv, Pt = {}, {}
    for t in TARGETS:
        Pv[t] = predict_dir(args, os.path.join(root, t), va, tok, 1)[:, 0]
        Pt[t] = predict_dir(args, os.path.join(root, t), te, tok, 1)[:, 0]
    Sv = predict_dir(args, os.path.join(root, "shared"), va, tok, 3)
    St = predict_dir(args, os.path.join(root, "shared"), te, tok, 3)

    out = {"concept_auc": {}, "cross_auc": {}, "label": {}, "deletion": {}}
    # concept / cross AUC, independent
    out["concept_auc"]["independent"] = {
        "insult": float(roc_auc_score(yt[:, 0], Pt["insult"])),
        "group": float(roc_auc_score(yt[:, 1], Pt["group"])),
    }
    out["cross_auc"]["independent"] = {
        "insult_expert_on_group": float(roc_auc_score(yt[:, 1], Pt["insult"])),
        "group_expert_on_insult": float(roc_auc_score(yt[:, 0], Pt["group"])),
    }
    out["concept_auc"]["shared"] = {
        "insult": float(roc_auc_score(yt[:, 0], St[:, 0])),
        "group": float(roc_auc_score(yt[:, 1], St[:, 1])),
    }
    out["cross_auc"]["shared"] = {
        "insult_head_on_group": float(roc_auc_score(yt[:, 1], St[:, 0])),
        "group_head_on_insult": float(roc_auc_score(yt[:, 0], St[:, 1])),
    }

    # label head: logistic on [insult, group, toxic], train val, test
    def label_metrics(Xv, Xt):
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xv, yv[:, 2])
        pt = clf.predict_proba(Xt)[:, 1]
        acc = accuracy_score(yt[:, 2], (pt >= 0.5).astype(int))
        f1 = f1_score(yt[:, 2], (pt >= 0.5).astype(int), average="macro")
        return clf, pt, float(acc), float(f1)

    _, _, acc_i, f1_i = label_metrics(np.stack([Pv[t] for t in TARGETS], 1), np.stack([Pt[t] for t in TARGETS], 1))
    _, _, acc_s, f1_s = label_metrics(Sv, St)
    out["label"]["independent"] = {"acc": acc_i, "macro_f1": f1_i}
    out["label"]["shared"] = {"acc": acc_s, "macro_f1": f1_s}

    # deletion: zero the insult concept prob and measure label-prob drop
    def deletion(probs, concept_idx):
        X = np.stack([probs[t] for t in TARGETS], 1) if isinstance(probs, dict) else probs.copy()
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
            np.stack([Pv[t] for t in TARGETS], 1) if isinstance(probs, dict) else Sv, yv[:, 2])
        base = clf.predict_proba(X)[:, 1]
        Xd = X.copy(); Xd[:, concept_idx] = 0.0
        dele = clf.predict_proba(Xd)[:, 1]
        d = base - dele
        pos = yt[:, 0] == 1
        return {"insult_pos_mean_drop": float(d[pos].mean()), "insult_neg_mean_drop": float(d[~pos].mean())}

    out["deletion"]["independent"] = deletion({t: Pt[t] for t in TARGETS}, 0)
    out["deletion"]["shared"] = deletion(St, 0)

    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["expert", "shared", "eval"])
    ap.add_argument("--target", default="insult", choices=TARGETS)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/act/ce_lora_pilot.jsonl")
    ap.add_argument("--root", default="results/ce_lora")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_len", type=int, default=256)
    args = ap.parse_args()
    if args.mode == "eval":
        args.out = args.out or os.path.join(args.root, "eval.json")
        evaluate(args)
    else:
        args.out = args.out or os.path.join(args.root, args.target if args.mode == "expert" else "shared")
        train(args)


if __name__ == "__main__":
    main()
