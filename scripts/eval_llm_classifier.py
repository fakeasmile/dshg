r"""Run the standalone Qwen3-4B LoRA classifier on a JSONL file.

User runs this on AutoDL after training.  The output contains probabilities; the
test labels are saved only for the final offline evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_llm_lora_classify import Classifier, DS, collate, hidden_size_of, read_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base_model", type=Path, default=Path("/root/autodl-tmp/Qwen3-4B"))
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--pooling", choices=["last", "mean"], default="last")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[: args.limit]
    print(f"rows={len(rows)}")
    if args.dry_run:
        print("dry run: not loading model")
        return

    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer
    from tqdm import tqdm

    tok = AutoTokenizer.from_pretrained(str(args.base_model), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    base = AutoModel.from_pretrained(str(args.base_model), trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
    backbone = PeftModel.from_pretrained(base, str(args.adapter))
    model = Classifier(backbone, hidden_size_of(base.config), pooling=args.pooling)
    device = next(model.backbone.parameters()).device
    model.head.to(device)
    model.head.load_state_dict(torch.load(args.head, map_location=device))
    model.eval()

    loader = DataLoader(DS(rows, tok, args.max_length), batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_token_id), num_workers=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        idx = 0
        for batch in tqdm(loader, desc="classify", leave=False, mininterval=10.0):
            labels = batch["label"].tolist()
            batch = {k: v.to(device) for k, v in batch.items() if k != "label"}
            logits = model(batch["input_ids"], batch["attention_mask"])
            probs = torch.softmax(logits.float(), -1)[:, 1].cpu().tolist()
            for y, p in zip(labels, probs):
                r = rows[idx]
                f.write(json.dumps({"text": r["text"], "label": int(y), "prob": float(p)}, ensure_ascii=False) + "\n")
                idx += 1
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
