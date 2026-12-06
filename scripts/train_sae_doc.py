"""MIS-CBM Step 1c: document-level SAE on frozen PLM representations.

Pools token states to one vector per document (CLS or mean), then trains an SAE
on documents. No labels, no fine-tuning. PLM script: user runs it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/sae_doc"))
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--pool", choices=["mean", "cls"], default="mean")
    p.add_argument("--expansion", type=int, default=4)
    p.add_argument("--l1", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--extract_batch", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


class SAE(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.enc = nn.Linear(d, h)
        self.dec = nn.Linear(h, d)

    def forward(self, x):
        act = torch.relu(self.enc(x))
        return self.dec(act), act


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]
    texts = [r.get("content", "") for r in rows]

    from transformers import AutoModel, AutoTokenizer
    from tqdm import tqdm

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=False)
    model = AutoModel.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    special_t = torch.tensor([int(i) for i in tokenizer.all_special_ids], device=device, dtype=torch.long)
    chunks: List[np.ndarray] = []
    starts = range(0, len(texts), args.extract_batch)
    pbar = tqdm(starts, desc="extract-doc", unit="batch", leave=False, mininterval=1.0)
    for i in pbar:
        batch = texts[i: i + args.extract_batch]
        enc = tokenizer(batch, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True)
        hidden = out.hidden_states[args.layer]
        if args.pool == "cls":
            pooled = hidden[:, 0, :]
        else:
            mask = enc["attention_mask"].bool() & ~torch.isin(enc["input_ids"], special_t)
            m = mask.float().unsqueeze(-1)
            pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        chunks.append(pooled.float().cpu().numpy())

    x = np.concatenate(chunks, axis=0).astype(np.float32)
    np.save(args.out_dir / "doc_states.npy", x.astype(np.float16))
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    np.save(args.out_dir / "norm_mean.npy", mean)
    np.save(args.out_dir / "norm_std.npy", std)
    x = (x - mean) / std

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
        pbar = tqdm(range(0, n, bs), desc=f"doc-sae e{ep + 1}", unit="batch", leave=False, mininterval=1.0)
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
                "d": d, "h": h, "layer": args.layer, "pool": args.pool,
                "expansion": args.expansion, "l1": args.l1, "max_length": args.max_length,
            },
        },
        args.out_dir / "sae_doc.pt",
    )
    (args.out_dir / "sae_doc_meta.json").write_text(
        json.dumps(
            {
                "n_docs": len(texts), "d": int(d), "h": int(h), "layer": args.layer,
                "pool": args.pool, "expansion": args.expansion, "l1": args.l1,
                "epochs": args.epochs, "model_path": str(args.model_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
