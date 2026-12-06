"""MIS-CBM Step 1d: top documents for document-level SAE features.

Selects sparse features by document frequency, then exports top documents for
LLM naming. No PLM forward needed; uses saved doc states.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--sae_dir", type=Path, default=Path("results/sae_doc"))
    p.add_argument("--out_dir", type=Path, default=Path("results/sae_doc_tops"))
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--n_features", type=int, default=300)
    p.add_argument("--max_freq", type=float, default=0.1)
    p.add_argument("--min_max", type=float, default=1e-4)
    p.add_argument("--limit", type=int, default=0)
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

    meta = json.loads((args.sae_dir / "sae_doc_meta.json").read_text(encoding="utf-8"))
    ckpt = torch.load(args.sae_dir / "sae_doc.pt", map_location="cpu")
    sae = SAE(ckpt["config"]["d"], ckpt["config"]["h"])
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    x = np.load(args.sae_dir / "doc_states.npy").astype(np.float32)
    mean = np.load(args.sae_dir / "norm_mean.npy")
    std = np.load(args.sae_dir / "norm_std.npy")
    x = (x - mean) / std
    if len(x) != len(texts):
        raise RuntimeError(f"doc state/text mismatch: {len(x)} vs {len(texts)}")

    with torch.inference_mode():
        _, act = sae(torch.from_numpy(x))
    act = act.numpy()

    max_act = act.max(axis=0)
    freq = (act > 0).mean(axis=0)
    mean_act = act.mean(axis=0)

    alive = max_act > args.min_max
    sel = alive & (freq <= args.max_freq)
    if int(sel.sum()) < args.n_features:
        print(f"only {int(sel.sum())} features under freq<={args.max_freq}; relaxing")
        sel = alive & (freq <= min(0.5, args.max_freq * 5))
    if int(sel.sum()) < args.n_features:
        print(f"still only {int(sel.sum())} features; using all alive")
        sel = alive
    idx = np.where(sel)[0]
    if len(idx) == 0:
        raise SystemExit("no alive features")
    order = idx[np.argsort(max_act[idx])[::-1]]
    selected = order[: args.n_features].tolist()

    results: Dict[str, List[dict]] = {}
    for f in selected:
        ids = np.argsort(act[:, f])[::-1][: args.top_k].tolist()
        items = []
        for d in ids:
            text = texts[d]
            snippet = text.replace("\n", " ")[:200]
            items.append(
                {
                    "doc_id": int(d),
                    "text": text,
                    "snippet": snippet,
                    "activation": float(act[d, f]),
                }
            )
        results[str(int(f))] = items

    feature_stats = {
        str(int(f)): {
            "max": float(max_act[f]),
            "freq": float(freq[f]),
            "mean": float(mean_act[f]),
        }
        for f in selected
    }
    (args.out_dir / "top_activations.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "feature_stats.json").write_text(
        json.dumps(feature_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "selected_features.json").write_text(
        json.dumps([int(f) for f in selected], ensure_ascii=False), encoding="utf-8"
    )
    print(f"selected={len(selected)} freq_mean={float(freq[selected].mean()):.4f} out={args.out_dir}")


if __name__ == "__main__":
    main()
