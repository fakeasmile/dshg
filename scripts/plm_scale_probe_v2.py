"""ScAle faithful-ish pilot v2 on full ToxiCN train/test.

Differences from v1:
- per-head attention scaling at the input to the output projection
  (forward_pre_hook on layer.attention.output.dense), not per-layer.
- full ToxiCN train (9,600), original test (2,411); no diag dependency.
- 10 epochs, LR 1e-3, L2 1e-4, grad accumulation 4, clip 5, s_max 10.
- CLS is used as the encoder readout token (the decoder last-token analogue).

PLM script: the user runs it. The assistant only writes/reviews it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from plm_probe_edits import read_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/TOXICN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/scale_probe_v2"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda_u", type=float, default=1e-4)
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--s_max", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


class TextDS(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int):
        self.enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        return item, torch.tensor(self.labels[i], dtype=torch.long)


def collate(batch, tokenizer):
    feats = [b[0] for b in batch]
    labels = torch.stack([b[1] for b in batch])
    out = tokenizer.pad(feats, padding=True, return_tensors="pt")
    return out, labels


def make_attn_pre_hook(u: nn.Parameter, layer: int, n_heads: int, head_dim: int, s_max: float):
    """Scale the CLS token's per-head input to the attention output projection."""
    def hook(module, args):
        x = args[0]
        bsz, seq, hidden = x.shape
        if seq == 0:
            return args
        scale = 1.0 + s_max * torch.tanh(u[layer])  # [n_heads]
        cls = x[:, 0, :].view(bsz, n_heads, head_dim) * scale.view(1, n_heads, 1)
        cls = cls.view(bsz, hidden).unsqueeze(1)
        rest = x[:, 1:, :]
        x_new = cls if seq == 1 else torch.cat([cls, rest], dim=1)
        return (x_new,)

    return hook


def make_mlp_hook(u: nn.Parameter, layer: int, s_max: float):
    """Scale the CLS token's MLP output."""
    def hook(module, inputs, output):
        scale = 1.0 + s_max * torch.tanh(u[layer])
        cls = output[:, :1, :] * scale
        rest = output[:, 1:, :]
        return cls if output.shape[1] == 1 else torch.cat([cls, rest], dim=1)

    return hook


def register_attn(backbone, u_attn: nn.Parameter, s_max: float):
    handles = []
    for i, layer in enumerate(backbone.encoder.layer):
        n_heads = layer.attention.self.num_attention_heads
        head_dim = layer.attention.self.attention_head_size
        handles.append(
            layer.attention.output.dense.register_forward_pre_hook(
                make_attn_pre_hook(u_attn, i, n_heads, head_dim, s_max)
            )
        )
    return handles


def register_mlp(backbone, u_mlp: nn.Parameter, s_max: float):
    handles = []
    for i, layer in enumerate(backbone.encoder.layer):
        handles.append(layer.output.dense.register_forward_hook(make_mlp_hook(u_mlp, i, s_max)))
    return handles


def evaluate(backbone, head, loader, device: str) -> Tuple[List[int], List[float]]:
    backbone.eval()
    head.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for batch, labels in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = head(backbone(**batch).last_hidden_state[:, 0, :])
            prob = torch.softmax(logits, dim=-1)[:, 1]
            ys.extend(labels.tolist())
            ps.extend(prob.float().cpu().tolist())
    return ys, ps


def score(ys: List[int], ps: List[float]) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    pred = [1 if p >= 0.5 else 0 for p in ps]
    return {
        "n": len(ys),
        "accuracy": float(accuracy_score(ys, pred)),
        "macro_f1": float(f1_score(ys, pred, average="macro")),
        "auc": float(roc_auc_score(ys, ps)),
    }


def train(
    backbone,
    head,
    u_attn: Optional[nn.Parameter],
    u_mlp: Optional[nn.Parameter],
    loader,
    device: str,
    args: argparse.Namespace,
    name: str,
):
    from tqdm import tqdm

    handles = []
    if u_attn is not None:
        handles += register_attn(backbone, u_attn, args.s_max)
    if u_mlp is not None:
        handles += register_mlp(backbone, u_mlp, args.s_max)

    params = [{"params": head.parameters(), "lr": args.lr}]
    if u_attn is not None:
        params.append({"params": [u_attn], "lr": args.lr})
    if u_mlp is not None:
        params.append({"params": [u_mlp], "lr": args.lr})
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()

    try:
        for ep in range(args.epochs):
            backbone.eval()
            head.train()
            opt.zero_grad(set_to_none=True)
            accum = 0
            pbar = tqdm(loader, desc=f"{name} e{ep + 1}", unit="batch", leave=False, mininterval=1.0)
            for batch, labels in pbar:
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = labels.to(device)
                logits = head(backbone(**batch).last_hidden_state[:, 0, :])
                loss = loss_fn(logits, labels)
                if u_attn is not None or u_mlp is not None:
                    reg = 0.0
                    if u_attn is not None:
                        reg = reg + args.lambda_u * u_attn.pow(2).sum()
                    if u_mlp is not None:
                        reg = reg + args.lambda_u * u_mlp.pow(2).sum()
                    loss = loss + reg
                (loss / args.accum_steps).backward()
                accum += 1
                if accum == args.accum_steps:
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in opt.param_groups for p in group["params"]], args.clip
                    )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            if accum > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for group in opt.param_groups for p in group["params"]], args.clip
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
    except Exception:
        for h in handles:
            h.remove()
        raise
    return handles


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    train_rows = read_json(args.train)
    test_rows = read_json(args.test)
    if args.limit and args.limit > 0:
        train_rows = train_rows[: args.limit]
        test_rows = test_rows[: args.limit]

    train_texts = [r.get("content", "") for r in train_rows]
    train_labels = [int(r.get("toxic", 0)) for r in train_rows]
    test_texts = [r.get("content", "") for r in test_rows]
    test_labels = [int(r.get("toxic", 0)) for r in test_rows]

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=False)
    backbone = AutoModel.from_pretrained(str(args.model_path), trust_remote_code=False)
    for p in backbone.parameters():
        p.requires_grad = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone.to(device)

    train_ds = TextDS(train_texts, train_labels, tokenizer, args.max_length)
    test_ds = TextDS(test_texts, test_labels, tokenizer, args.max_length)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer), num_workers=0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda b: collate(b, tokenizer), num_workers=0,
    )

    hidden = backbone.config.hidden_size
    n_layers = len(backbone.encoder.layer)
    n_heads = backbone.encoder.layer[0].attention.self.num_attention_heads

    # Baseline: head only, same schedule.
    head0 = nn.Linear(hidden, 2).to(device)
    train(backbone, head0, None, None, train_loader, device, args, "head")
    ys0, ps0 = evaluate(backbone, head0, test_loader, device)
    base = score(ys0, ps0)

    # ScAle: per-head attention + per-layer MLP, CLS readout.
    head1 = nn.Linear(hidden, 2).to(device)
    u_attn = nn.Parameter(torch.zeros(n_layers, n_heads, device=device))
    u_mlp = nn.Parameter(torch.zeros(n_layers, device=device))
    handles = train(backbone, head1, u_attn, u_mlp, train_loader, device, args, "scale")
    ys1, ps1 = evaluate(backbone, head1, test_loader, device)
    for h in handles:
        h.remove()
    scale = score(ys1, ps1)

    metrics = {
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "params_scale": n_layers * n_heads + n_layers,
        "epochs": args.epochs,
        "lr": args.lr,
        "lambda_u": args.lambda_u,
        "accum_steps": args.accum_steps,
        "clip": args.clip,
        "head_only": base,
        "scale": scale,
        "delta_macro_f1": scale["macro_f1"] - base["macro_f1"],
        "delta_auc": scale["auc"] - base["auc"],
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    scalars = {
        "attn_effective": (1.0 + args.s_max * torch.tanh(u_attn)).detach().cpu().tolist(),
        "mlp_effective": (1.0 + args.s_max * torch.tanh(u_mlp)).detach().cpu().tolist(),
        "attn_u": u_attn.detach().cpu().tolist(),
        "mlp_u": u_mlp.detach().cpu().tolist(),
    }
    (args.out_dir / "scalars.json").write_text(
        json.dumps(scalars, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# ScAle pilot v2 (full ToxiCN, per-head)",
        "",
        f"train={len(train_rows)} test={len(test_rows)} layers={n_layers} heads={n_heads} "
        f"scalars={metrics['params_scale']} epochs={args.epochs}",
        "",
        "| head | acc | macro-F1 | AUC |",
        "|---|---:|---:|---:|",
        f"| head-only | {base['accuracy']:.4f} | {base['macro_f1']:.4f} | {base['auc']:.4f} |",
        f"| ScAle | {scale['accuracy']:.4f} | {scale['macro_f1']:.4f} | {scale['auc']:.4f} |",
        "",
        f"Δmacro-F1={metrics['delta_macro_f1']:+.4f}  ΔAUC={metrics['delta_auc']:+.4f}",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"out: {args.out_dir}")


if __name__ == "__main__":
    main()
