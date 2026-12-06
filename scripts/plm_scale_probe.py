"""ScAle pilot for text classification: bounded CLS activation scaling.

Frozen Chinese RoBERTa; learn one bounded scalar per layer for the CLS
attention output and one for the CLS MLP output. Task labels only, no concept
labels, no LoRA. This is a per-layer approximation of ScAle (per-head scaling
would need a custom attention forward).

PLM script: the user runs it. The assistant only writes/reviews it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from plm_probe_edits import read_json, read_jsonl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/TOXICN/test.json"))
    p.add_argument("--diag", type=Path, default=Path("results/diag/samples.jsonl"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/scale_probe"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_scalar", type=float, default=1e-2)
    p.add_argument("--lambda_u", type=float, default=1e-3)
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


def make_hook(u: nn.Parameter, idx: int, s_max: float):
    def hook(module, inputs, output):
        scale = 1.0 + s_max * torch.tanh(u[idx])
        first = output[:, :1, :] * scale
        rest = output[:, 1:, :]
        return torch.cat([first, rest], dim=1)

    return hook


def register_scales(backbone, u_attn: nn.Parameter, u_mlp: nn.Parameter, s_max: float):
    handles = []
    for i, layer in enumerate(backbone.encoder.layer):
        handles.append(layer.attention.output.dense.register_forward_hook(make_hook(u_attn, i, s_max)))
        handles.append(layer.output.dense.register_forward_hook(make_hook(u_mlp, i, s_max)))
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


def train_head(backbone, head, loader, device: str, epochs: int, lr: float, name: str) -> None:
    from tqdm import tqdm

    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        backbone.eval()
        head.train()
        pbar = tqdm(loader, desc=f"{name} e{ep + 1}", unit="batch", leave=False, mininterval=1.0)
        for batch, labels in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = labels.to(device)
            logits = head(backbone(**batch).last_hidden_state[:, 0, :])
            loss = loss_fn(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")


def train_scale(
    backbone,
    head,
    u_attn: nn.Parameter,
    u_mlp: nn.Parameter,
    loader,
    device: str,
    epochs: int,
    lr_head: float,
    lr_scalar: float,
    lambda_u: float,
    s_max: float,
    name: str,
):
    from tqdm import tqdm

    handles = register_scales(backbone, u_attn, u_mlp, s_max)
    opt = torch.optim.Adam(
        [
            {"params": head.parameters(), "lr": lr_head},
            {"params": [u_attn, u_mlp], "lr": lr_scalar},
        ]
    )
    loss_fn = nn.CrossEntropyLoss()
    try:
        for ep in range(epochs):
            backbone.eval()
            head.train()
            pbar = tqdm(loader, desc=f"{name} e{ep + 1}", unit="batch", leave=False, mininterval=1.0)
            for batch, labels in pbar:
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = labels.to(device)
                logits = head(backbone(**batch).last_hidden_state[:, 0, :])
                reg = lambda_u * (u_attn.pow(2).mean() + u_mlp.pow(2).mean())
                loss = loss_fn(logits, labels) + reg
                opt.zero_grad()
                loss.backward()
                opt.step()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
    except Exception:
        for h in handles:
            h.remove()
        raise
    return handles


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    train = read_json(args.train)
    test = read_json(args.test)
    diag_ids = set()
    if args.diag.exists():
        diag_ids = {r["id"] for r in read_jsonl(args.diag)}
    train_rows = [(i, r) for i, r in enumerate(train) if i not in diag_ids]
    if args.limit and args.limit > 0:
        train_rows = train_rows[: args.limit]
        test = test[: args.limit]

    train_texts = [r.get("content", "") for _, r in train_rows]
    train_labels = [int(r.get("toxic", 0)) for _, r in train_rows]
    test_texts = [r.get("content", "") for r in test]
    test_labels = [int(r.get("toxic", 0)) for r in test]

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

    # Baseline: head only, same data/epochs.
    head0 = nn.Linear(hidden, 2).to(device)
    train_head(backbone, head0, train_loader, device, args.epochs, args.lr_head, "head")
    ys0, ps0 = evaluate(backbone, head0, test_loader, device)
    base = score(ys0, ps0)

    # ScAle: bounded per-layer CLS attention/MLP scalars.
    head1 = nn.Linear(hidden, 2).to(device)
    u_attn = nn.Parameter(torch.zeros(n_layers, device=device))
    u_mlp = nn.Parameter(torch.zeros(n_layers, device=device))
    handles = train_scale(
        backbone, head1, u_attn, u_mlp, train_loader, device,
        args.epochs, args.lr_head, args.lr_scalar, args.lambda_u, args.s_max, "scale",
    )
    # keep hooks active for evaluation, then remove
    ys1, ps1 = evaluate(backbone, head1, test_loader, device)
    for h in handles:
        h.remove()
    scale = score(ys1, ps1)

    metrics = {
        "n_train": len(train_rows),
        "n_test": len(test),
        "n_layers": n_layers,
        "params_scalar": 2 * n_layers,
        "head_only": base,
        "scale": scale,
        "delta_macro_f1": scale["macro_f1"] - base["macro_f1"],
        "delta_auc": scale["auc"] - base["auc"],
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    scalars = {
        "attention_effective": [float(1.0 + args.s_max * math.tanh(x)) for x in u_attn.detach().cpu().tolist()],
        "mlp_effective": [float(1.0 + args.s_max * math.tanh(x)) for x in u_mlp.detach().cpu().tolist()],
        "attention_u": [float(x) for x in u_attn.detach().cpu().tolist()],
        "mlp_u": [float(x) for x in u_mlp.detach().cpu().tolist()],
    }
    (args.out_dir / "scalars.json").write_text(
        json.dumps(scalars, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# ScAle pilot (ToxiCN)",
        "",
        f"train={len(train_rows)} test={len(test)} layers={n_layers} scalars={2 * n_layers}",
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
