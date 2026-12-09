"""Extract frozen Qwen3-4B features for clauses and full texts.

The clause encoder is the backbone of the support-bound concept layer; features
are cached so the concept bank can be trained without touching the 4B model.

Usage (remote):
    python scripts/extract_qwen_feats.py --model /root/autodl-tmp/Qwen3-4B-Instruct \
        --out data/qwen3_feats.npz
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SPLIT_RE = re.compile(r"[，。！？；、,.!?;\n\r]+")
MAX_CLAUSES = 6


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clause_spans(text: str) -> list[tuple[int, int]]:
    spans, last = [], 0
    for m in SPLIT_RE.finditer(text):
        if m.start() > last:
            spans.append((last, m.start()))
        last = m.end()
    if last < len(text):
        spans.append((last, len(text)))
    spans = [(a, b) for a, b in spans if text[a:b].strip()]
    if not spans:
        return [(0, len(text))]
    if len(spans) > MAX_CLAUSES:
        spans = spans[:MAX_CLAUSES - 1] + [(spans[MAX_CLAUSES - 1][0], spans[-1][1])]
    return spans


@torch.no_grad()
def encode(model, tok, texts, device, layer, max_len, bs=32, mode="mean"):
    out = []
    for i in tqdm(range(0, len(texts), bs), leave=False, mininterval=2.0, desc="enc"):
        batch = texts[i:i + bs]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        h = model(**enc, output_hidden_states=True).hidden_states[layer]
        mask = enc["attention_mask"].bool()
        for b in range(h.size(0)):
            x = h[b][mask[b]]
            out.append(x.mean(0).float().cpu().numpy() if mode == "mean" else x[-1].float().cpu().numpy())
    return np.stack(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/Qwen3-4B-Instruct")
    ap.add_argument("--out", default="data/qwen3_feats.npz")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--clause_len", type=int, default=64)
    ap.add_argument("--mode", default="mean", choices=["mean", "last"])
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map=device)
    model.eval()

    payload = {}
    for split in ("train", "val", "test"):
        rows = read_jsonl(ROOT / "data" / "llm_classification" / f"{split}.jsonl")
        texts = [r["text"] for r in rows]
        full = encode(model, tok, texts, device, args.layer, args.max_len, args.bs, args.mode)
        all_clauses, owners = [], []
        for i, t in enumerate(texts):
            for a, b in clause_spans(t):
                all_clauses.append(t[a:b])
                owners.append(i)
        cl = encode(model, tok, all_clauses, device, args.layer, args.clause_len, args.bs, args.mode)
        counts = np.bincount(owners, minlength=len(texts))
        payload[f"{split}_full"] = full.astype(np.float16)
        payload[f"{split}_clause"] = cl.astype(np.float16)
        payload[f"{split}_count"] = counts.astype(np.int32)
        payload[f"{split}_label"] = np.array([r["label"] for r in rows], dtype=np.int64)
        print(split, full.shape, cl.shape, counts.mean(), flush=True)

    out = ROOT / args.out
    np.savez_compressed(out, **payload)
    print("saved", out, out.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
