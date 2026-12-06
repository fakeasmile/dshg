r"""LoRA fine-tuning for structured concept extraction (CET).

LLM script: the user runs it on the AutoDL box.  The model learns to map a
Chinese post to a JSON list of target/argument/group/hateful quadruples, using
STATE ToxiCN as supervision.

Prerequisites on the LLM box:
  pip install -U transformers peft accelerate
  model at /root/autodl-tmp/glm-4-9b-chat
  data/llm_extraction/{train,val}.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/llm_extraction/train.jsonl"))
    p.add_argument("--val", type=Path, default=Path("data/llm_extraction/val.jsonl"))
    p.add_argument("--model_path", type=Path, default=Path("/root/autodl-tmp/Qwen3-4B-Instruct-2507"))
    p.add_argument("--out_dir", type=Path, default=Path("results/llm_cet_lora"))
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", type=str, default="all-linear")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001
        parts = []
        for m in messages:
            parts.append(f"<|{m['role']}|>\n{m['content']}")
        parts.append("<|assistant|>\n")
        return "\n".join(parts)


class CETDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.eos = tokenizer.eos_token_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.rows[idx]
        prompt = build_prompt(self.tokenizer, r["messages"][:-1])
        answer = r["messages"][-1]["content"]
        p_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        a_ids = self.tokenizer(answer, add_special_tokens=False).input_ids + [self.eos]
        # Keep at least 32 answer tokens if the prompt is too long.
        a_ids = a_ids[: max(1, self.max_length - 32)]
        p_ids = p_ids[: max(1, self.max_length - len(a_ids))]
        input_ids = (p_ids + a_ids)[: self.max_length]
        labels = ([-100] * len(p_ids) + a_ids)[: self.max_length]
        if len(input_ids) == 0:
            input_ids = [self.eos]
            labels = [self.eos]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
        }


def collate(batch: List[Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(b["input_ids"].numel() for b in batch)
    input_ids, labels, mask = [], [], []
    for b in batch:
        n = b["input_ids"].numel()
        pad = max_len - n
        input_ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        mask.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
    return {"input_ids": torch.stack(input_ids), "labels": torch.stack(labels), "attention_mask": torch.stack(mask)}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val)
    if args.limit:
        train_rows = train_rows[: args.limit]
        val_rows = val_rows[: max(1, args.limit // 10)]
    print(f"train={len(train_rows)} val={len(val_rows)}")
    if args.dry_run:
        for r in train_rows[:2]:
            print(json.dumps(r, ensure_ascii=False)[:500])
        print("dry run: not loading model")
        return
    if not args.model_path.exists():
        raise FileNotFoundError(f"model path not found: {args.model_path}")

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from tqdm import tqdm

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=(args.target_modules.split(",") if "," in args.target_modules else args.target_modules),
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    device = next(model.parameters()).device

    train_ds = CETDataset(train_rows, tokenizer, args.max_length)
    val_ds = CETDataset(val_rows, tokenizer, args.max_length)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
        num_workers=0,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    updates = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(updates * args.warmup_ratio), num_training_steps=max(1, updates)
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False, mininterval=10.0)
        for step, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            loss.backward()
            running += float(loss.detach().cpu()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
        # validation loss
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vl += float(model(**batch).loss.detach().cpu())
                vn += 1
        print(f"epoch {epoch}: train_loss={running / max(1, len(train_loader)):.4f} val_loss={vl / max(1, vn):.4f}")
        model.save_pretrained(out_dir / f"epoch{epoch}")
        tokenizer.save_pretrained(out_dir / f"epoch{epoch}")
    model.save_pretrained(out_dir / "final")
    tokenizer.save_pretrained(out_dir / "final")
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
