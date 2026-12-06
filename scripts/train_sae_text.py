"""MIS-CBM Step 1a: extract full-text token states and train a sparse autoencoder.

Frozen Chinese RoBERTa; token-level hidden states from one layer; SAE with
L1 sparsity. No labels, no fine-tuning. PLM script: user runs it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/sae"))
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--expansion", type=int, default=4)
    p.add_argument("--l1", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--extract_batch", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]
    texts = [r.get("content", "") for r in rows]

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=False)
    model = AutoModel.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"  # type: ignore[name-defined]
    model.to(device)

    from tqdm import tqdm

    special_ids = [int(i) for i in tokenizer.all_special_ids]
    special_t = torch.tensor(special_ids, device=device, dtype=torch.long)

    chunks: List[np.ndarray] = []
    starts = range(0, len(texts), args.extract_batch)
    pbar = tqdm(starts, desc="extract", unit="batch", leave=False, mininterval=1.0)
    for i in pbar:
        batch = texts[i: i + args.extract_batch]
        enc = tokenizer(batch, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True)
        hidden = out.hidden_states[args.layer]  # [B,T,D]
        special = torch.isin(enc["input_ids"], special_t)
        mask = enc["attention_mask"].bool() & ~special
        chunks.append(hidden[mask].float().cpu().numpy())

    states = np.concatenate(chunks, axis=0).astype(np.float16)
    np.save(args.out_dir / "states.npy", states)
    states_f = states.astype(np.float32)
    mean = states_f.mean(axis=0)
    std = states_f.std(axis=0) + 1e-6
    np.save(args.out_dir / "norm_mean.npy", mean)
    np.save(args.out_dir / "norm_std.npy", std)

    x = (states_f - mean) / std
    del states_f

    import torch.nn as nn

    class SAE(nn.Module):
        def __init__(self, d: int, h: int):
            super().__init__()
            self.enc = nn.Linear(d, h)
            self.dec = nn.Linear(h, d)

        def forward(self, z):
            act = torch.relu(self.enc(z))
            return self.dec(act), act

    d = x.shape[1]
    h = d * args.expansion
    sae = SAE(d, h).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr)
    torch.manual_seed(args.seed)
    xt = torch.from_numpy(x)
    n = xt.shape[0]
    bs = args.batch_size

    for ep in range(args.epochs):
        perm = torch.randperm(n)
        total = 0.0
        steps = 0
        pbar = tqdm(range(0, n, bs), desc=f"sae e{ep + 1}", unit="batch", leave=False, mininterval=1.0)
        for j in pbar:
            idx = perm[j: j + bs]
            batch = xt[idx].to(device)
            xhat, act = sae(batch)
            loss = torch.mean((xhat - batch) ** 2) + args.l1 * act.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        print(f"epoch {ep + 1}/{args.epochs} loss={total / max(1, steps):.6f}")

    torch.save(
        {
            "state_dict": sae.state_dict(),
            "config": {
                "d": d, "h": h, "layer": args.layer, "expansion": args.expansion,
                "l1": args.l1, "max_length": args.max_length,
            },
        },
        args.out_dir / "sae.pt",
    )
    (args.out_dir / "sae_meta.json").write_text(
        json.dumps(
            {
                "n_tokens": int(n), "d": int(d), "h": int(h), "layer": args.layer,
                "expansion": args.expansion, "l1": args.l1, "epochs": args.epochs,
                "n_docs": len(texts), "model_path": str(args.model_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
