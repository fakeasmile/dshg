r"""Standalone Qwen3-4B LoRA classifier for TOXICN.

This is the LLM-first baseline: no X-CBM, no concept bottleneck.  The LLM is
adapted directly on the hate-speech label.  The user runs it on AutoDL.

Architecture: Qwen3 backbone + LoRA + linear head on the last non-pad token.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/llm_classification/train.jsonl"))
    p.add_argument("--val", type=Path, default=Path("data/llm_classification/val.jsonl"))
    p.add_argument("--model_path", type=Path, default=Path("/root/autodl-tmp/Qwen3-4B"))
    p.add_argument("--out_dir", type=Path, default=Path("results/llm_classifier"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", type=str, default="all-linear")
    p.add_argument("--pooling", choices=["last", "mean"], default="last")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def hidden_size_of(cfg) -> int:
    for attr in ("hidden_size", "d_model"):
        v = getattr(cfg, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    tc = getattr(cfg, "text_config", None)
    if tc is not None:
        for attr in ("hidden_size", "d_model"):
            v = getattr(tc, attr, None)
            if isinstance(v, int) and v > 0:
                return v
    raise ValueError("cannot infer hidden size from config")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class DS(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tok, max_length: int):
        self.rows = rows
        self.tok = tok
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        r = self.rows[i]
        enc = self.tok(r["text"], truncation=True, max_length=self.max_length, padding=False)
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
        }


def collate(batch: List[Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(b["input_ids"].numel() for b in batch)
    ids, mask = [], []
    for b in batch:
        n = b["input_ids"].numel()
        pad = max_len - n
        ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        mask.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
    return {"input_ids": torch.stack(ids), "attention_mask": torch.stack(mask), "label": torch.stack([b["label"] for b in batch])}


class Classifier(nn.Module):
    def __init__(self, backbone, hidden_size: int, pooling: str = "last"):
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.head = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        if self.pooling == "mean":
            m = attention_mask.unsqueeze(-1).float()
            pooled = (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        else:
            lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
            pooled = h[torch.arange(h.size(0), device=h.device), lengths]
        # The head is kept in fp32 for stable classification; autocast may
        # return bf16 hidden states, so cast explicitly.
        return self.head(pooled.float())


@torch.no_grad()
def evaluate(model, loader, device: str):
    from sklearn.metrics import f1_score, roc_auc_score

    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch["input_ids"], batch["attention_mask"])
        ps.extend(torch.softmax(logits.float(), -1)[:, 1].cpu().tolist())
        ys.extend(batch["label"].cpu().tolist())
    pred = [1 if p >= 0.5 else 0 for p in ps]
    try:
        auc = float(roc_auc_score(ys, ps))
    except ValueError:
        auc = 0.0
    m = {
        "macro_f1": float(f1_score(ys, pred, average="macro")),
        "auc": auc,
        "accuracy": float(sum(int(a == b) for a, b in zip(ys, pred)) / len(ys)),
    }
    return m, ys, ps


def main() -> None:
    args = parse_args()
    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val)
    if args.limit:
        train_rows = train_rows[: args.limit]
        val_rows = val_rows[: max(1, args.limit // 10)]
    print(f"train={len(train_rows)} val={len(val_rows)}")
    if args.dry_run:
        print("dry run: not loading model")
        return
    if not args.model_path.exists():
        raise FileNotFoundError(f"model path not found: {args.model_path}")

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
    from tqdm import tqdm

    tok = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    base = AutoModel.from_pretrained(str(args.model_path), trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    hidden_size = hidden_size_of(base.config)
    cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=(args.target_modules.split(",") if "," in args.target_modules else args.target_modules),
        bias="none",
    )
    backbone = get_peft_model(base, cfg)
    model = Classifier(backbone, hidden_size, pooling=args.pooling)
    device = next(model.backbone.parameters()).device
    model.head.to(device)
    model.backbone.print_trainable_parameters()

    train_loader = DataLoader(DS(train_rows, tok, args.max_length), batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id), num_workers=0)
    val_loader = DataLoader(DS(val_rows, tok, args.max_length), batch_size=args.batch_size * 2, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_token_id), num_workers=0)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if n.startswith("head.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}],
        weight_decay=0.01,
    )
    updates = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(updates * 0.06), num_training_steps=max(1, updates))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False, mininterval=20.0)
        for step, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(batch["input_ids"], batch["attention_mask"])
                loss = nn.functional.cross_entropy(logits, batch["label"]) / args.grad_accum
            loss.backward()
            running += float(loss.detach().cpu()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        m, ys, ps = evaluate(model, val_loader, device)
        print(f"epoch {epoch}: loss={running / max(1, len(train_loader)):.4f} val_f1={m['macro_f1']:.4f} auc={m['auc']:.4f}")
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            model.backbone.save_pretrained(args.out_dir / "adapter")
            tok.save_pretrained(args.out_dir / "adapter")
            torch.save(model.head.state_dict(), args.out_dir / "head.pt")
            (args.out_dir / "val_metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
            with open(args.out_dir / "val_predictions.jsonl", "w", encoding="utf-8") as f:
                for r, y, p in zip(val_rows, ys, ps):
                    f.write(json.dumps({"text": r["text"], "label": y, "prob": p}, ensure_ascii=False) + "\n")
    print(f"best val_f1={best:.4f}")


if __name__ == "__main__":
    main()
