"""MIS-CBM Step 1b: export top-activating documents/spans for SAE features.

Loads the trained SAE and frozen PLM; pass 1 computes document max activations;
pass 2 recovers char spans for the selected features. PLM script: user runs it.
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

STOP_TOKENS = {
    "的", "了", "是", "在", "我", "你", "他", "她", "它", "们", "这", "那",
    "有", "和", "就", "都", "也", "很", "吗", "吧", "啊", "呢", "呀", "哦",
    "嗯", "个", "一", "与", "及", "或", "而", "但", "却", "又", "还", "被",
    "把", "让", "给", "对", "从", "到", "于", "为", "以", "因", "所", "其",
    "之", "者", "着", "过", "地", "得",
}


def is_content_token(tokenizer, token_id: int, cache: Dict[int, bool]) -> bool:
    if token_id in cache:
        return cache[token_id]
    s = tokenizer.decode([int(token_id)]).strip()
    if not s:
        ok = False
    elif s in STOP_TOKENS:
        ok = False
    else:
        ok = not all(ch.isspace() or unicodedata.category(ch).startswith("P") for ch in s)
    cache[token_id] = ok
    return ok


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--sae_dir", type=Path, default=Path("results/sae"))
    p.add_argument("--out_dir", type=Path, default=Path("results/sae_tops"))
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--n_features", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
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


def load_sae(sae_dir: Path, device: str) -> Tuple[SAE, Dict, np.ndarray, np.ndarray]:
    meta = json.loads((sae_dir / "sae_meta.json").read_text(encoding="utf-8"))
    ckpt = torch.load(sae_dir / "sae.pt", map_location=device)
    sae = SAE(ckpt["config"]["d"], ckpt["config"]["h"]).to(device)
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()
    mean = np.load(sae_dir / "norm_mean.npy")
    std = np.load(sae_dir / "norm_std.npy")
    return sae, meta, mean, std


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

    sae, meta, mean, std = load_sae(args.sae_dir, device)
    layer = int(meta["layer"])
    h = int(meta["h"])
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32)
    std_t = torch.tensor(std, device=device, dtype=torch.float32)
    special_t = torch.tensor([int(i) for i in tokenizer.all_special_ids], device=device, dtype=torch.long)

    doc_max = np.zeros((len(texts), h), dtype=np.float32)
    content_cache: Dict[int, bool] = {}
    starts = range(0, len(texts), args.batch_size)
    pbar = tqdm(starts, desc="pass1", unit="batch", leave=False, mininterval=1.0)
    for i in pbar:
        batch = texts[i: i + args.batch_size]
        enc = tokenizer(batch, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True)
            hidden = out.hidden_states[layer]
            _, act = sae((hidden - mean_t) / std_t)
        valid = enc["attention_mask"].bool() & ~torch.isin(enc["input_ids"], special_t)
        valid_np = valid.cpu().numpy().copy()
        ids_np = enc["input_ids"].cpu().tolist()
        for b in range(valid_np.shape[0]):
            for j in range(valid_np.shape[1]):
                if valid_np[b, j] and not is_content_token(tokenizer, ids_np[b][j], content_cache):
                    valid_np[b, j] = 0
        for b in range(hidden.shape[0]):
            m = torch.tensor(valid_np[b], device=device, dtype=torch.bool)
            if m.any():
                doc_max[i + b] = act[b][m].max(dim=0).values.float().cpu().numpy()

    max_act = doc_max.max(axis=0)
    freq = (doc_max > 0).mean(axis=0)
    alive = np.where(max_act > 1e-4)[0]
    if len(alive) == 0:
        raise SystemExit("no alive SAE features")
    order = alive[np.argsort(max_act[alive])[::-1]]
    selected = order[: args.n_features].tolist()

    top_docs: Dict[int, List[int]] = {}
    doc_to_feats: Dict[int, List[Tuple[int, int, float]]] = {}
    for f in selected:
        ids = np.argsort(doc_max[:, f])[::-1][: args.top_k].tolist()
        top_docs[f] = ids
        for rank, d in enumerate(ids):
            doc_to_feats.setdefault(int(d), []).append((int(f), rank, float(doc_max[d, f])))

    results: Dict[int, List[dict]] = {int(f): [] for f in selected}
    starts2 = sorted(doc_to_feats)
    pbar = tqdm(starts2, desc="pass2", unit="doc", leave=False, mininterval=1.0)
    for d in pbar:
        text = texts[d]
        enc = tokenizer(
            text,
            truncation=True,
            max_length=args.max_length,
            padding=False,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True)
            hidden = out.hidden_states[layer]
            _, act = sae((hidden - mean_t) / std_t)
        act = act[0]
        ids = enc["input_ids"][0].tolist()
        valid = [
            j for j, (s, e) in enumerate(offsets)
            if e > s and ids[j] not in tokenizer.all_special_ids
            and is_content_token(tokenizer, ids[j], content_cache)
        ]
        if not valid:
            continue
        for f, rank, doc_act in doc_to_feats[d]:
            vals = [(float(act[j, f].item()), j) for j in valid]
            val, j = max(vals)
            s, e = offsets[j]
            snippet = text[max(0, s - 40): min(len(text), e + 40)].replace("\n", " ")
            results[f].append(
                {
                    "doc_id": d,
                    "text": text,
                    "span": text[s:e],
                    "snippet": snippet,
                    "char_start": s,
                    "char_end": e,
                    "activation": float(val),
                }
            )

    top_activations = {str(f): results[f] for f in selected}
    feature_stats = {
        str(f): {
            "max": float(max_act[f]),
            "freq": float(freq[f]),
            "mean": float(doc_max[:, f].mean()),
        }
        for f in selected
    }
    (args.out_dir / "top_activations.json").write_text(
        json.dumps(top_activations, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "feature_stats.json").write_text(
        json.dumps(feature_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "selected_features.json").write_text(
        json.dumps(selected, ensure_ascii=False), encoding="utf-8"
    )
    print(f"selected={len(selected)} docs={len(starts2)} out={args.out_dir}")


if __name__ == "__main__":
    main()
