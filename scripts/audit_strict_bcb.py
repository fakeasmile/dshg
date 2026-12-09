r"""Certificate for a strictly bound CBM.

Two checks that follow directly from the theory:

1. **Locality by construction**: replace the clause and sentence texts with a
   donor's while keeping target/argument/span texts fixed.  A model whose
   concepts are all bound to sub-sentence regions must not change its
   prediction; a model with sentence-bound concepts may change, and the flip
   rate is exactly the price of those concepts.
2. **Region report**: per-concept region, mean region length, probe rho on the
   selected region vs the best region (from ``regions_strict.json``).

Outputs ``results/bcb_strict/<tag>/certificate.json``.

Run:
    python scripts\audit_strict_bcb.py --tag latent_span
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_region_text_cache import RegionTextDataset, collate as region_collate, load_concept_map  # noqa: E402
from region_utils import REGIONS, build_role_span_map, region_texts  # noqa: E402
from train_strict_bcb import StrictBCB  # noqa: E402
from xcbm_stage1 import load_json, split_train_val  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
CONCEPT_TRAIN = Path(
    r"D:\fscbm\data\processed\TOXICN\glm-4-9b-chat\concept_train_glm-4-9b-chat_v2_3level.json"
)
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "bcb_strict")
    p.add_argument("--regions", type=Path, default=WORKSPACE / "results" / "bcb" / "regions_strict.json")
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--concept_train", type=Path, default=CONCEPT_TRAIN)
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


def tokenize_texts(texts: List[str], tok: Any, max_length: int) -> List[Dict[str, torch.Tensor]]:
    out = []
    for t in texts:
        enc = tok(t, truncation=True, max_length=max_length, padding=False, return_token_type_ids=True)
        n = len(enc["input_ids"])
        out.append(
            {
                "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
                "token_type_ids": torch.tensor(enc.get("token_type_ids", [0] * n), dtype=torch.long),
            }
        )
    return out


@torch.no_grad()
def infer(model: StrictBCB, texts_batch: List[List[str]], tok: Any, device: str, max_length: int) -> np.ndarray:
    """texts_batch: B samples x 5 region texts."""
    flat = [t for sample in texts_batch for t in sample]
    encs = tokenize_texts(flat, tok, max_length)
    max_len = max(e["input_ids"].numel() for e in encs)
    ids = torch.zeros(len(encs), max_len, dtype=torch.long)
    mask = torch.zeros(len(encs), max_len, dtype=torch.long)
    tt = torch.zeros(len(encs), max_len, dtype=torch.long)
    for i, e in enumerate(encs):
        n = e["input_ids"].numel()
        ids[i, :n] = e["input_ids"]
        mask[i, :n] = e["attention_mask"]
        tt[i, :n] = e["token_type_ids"]
    out = model(bsz=len(texts_batch), input_ids=ids.to(device), attention_mask=mask.to(device), token_type_ids=tt.to(device))
    return torch.softmax(out["logits"], -1)[:, 1].cpu().numpy()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = args.out_dir / args.tag / "best.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assignment = ck["assignment"]
    ck_args = ck["args"]

    tok = AutoTokenizer.from_pretrained(str(args.plm))
    base = AutoModel.from_pretrained(str(args.plm))
    model = StrictBCB(base, base.config.hidden_size, assignment, dropout=0.1, pool=ck_args.get("pool", "mean")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    role_map = build_role_span_map([WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json", WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json"])
    common = []
    for r in val_rows:
        content = str(r["content"])
        roles = role_map.get(content, {"target": [], "argument": []})
        if not roles.get("target") and not roles.get("argument"):
            continue
        t = region_texts(content, roles)
        if t["span"].strip() and t["sentence"].strip():
            common.append((r, t))
    print(f"n={len(common)} assignment={ {REGIONS[i]: assignment.count(i) for i in set(assignment)} }", flush=True)

    rng = random.Random(0)
    donors = [t for _, t in common]
    rng.shuffle(donors)

    orig_probs: List[np.ndarray] = []
    swap_probs: List[np.ndarray] = []
    for i in tqdm(range(0, len(common), args.batch_size), leave=False, mininterval=2.0, desc="certify"):
        batch = common[i : i + args.batch_size]
        orig = [[t[name] for name in REGIONS] for _, t in batch]
        swapped = []
        for j, (_, t) in enumerate(batch):
            d = donors[(i + j) % len(donors)]
            swapped.append([t["target"], t["argument"], t["span"], d["clause"], d["sentence"]])
        orig_probs.append(infer(model, orig, tok, device, args.max_length))
        swap_probs.append(infer(model, swapped, tok, device, args.max_length))

    p0 = np.concatenate(orig_probs)
    p1 = np.concatenate(swap_probs)
    delta = np.abs(p0 - p1)
    cert = {
        "tag": args.tag,
        "n": len(common),
        "assignment_counts": {REGIONS[i]: assignment.count(i) for i in sorted(set(assignment))},
        "context_swap": {
            "mean_abs_delta": float(delta.mean()),
            "median_abs_delta": float(np.median(delta)),
            "flip_rate": float(((p0 >= 0.5) != (p1 >= 0.5)).mean()),
            "agreement": float(((p0 >= 0.5) == (p1 >= 0.5)).mean()),
        },
        "sentence_bound_fraction": float(assignment.count(REGIONS.index("sentence")) / len(assignment)),
        "mean_region_len_sentence": float(np.mean([len(t["sentence"]) for _, t in common])),
        "mean_region_len_span": float(np.mean([len(t["span"]) for _, t in common])),
    }
    if args.regions.exists():
        reg = json.loads(args.regions.read_text(encoding="utf-8"))
        rho_sel = []
        rho_best = []
        for j, region_idx in enumerate(assignment):
            name = REGIONS[region_idx]
            rho_sel.append(reg["per_concept"][j]["rho"][name])
            rho_best.append(reg["per_concept"][j]["best_rho"])
        cert["probe"] = {
            "mean_rho_selected": float(np.mean(rho_sel)),
            "mean_rho_best": float(np.mean(rho_best)),
            "mean_rho_loss": float(np.mean(np.array(rho_best) - np.array(rho_sel))),
        }
    out_path = args.out_dir / args.tag / "certificate.json"
    out_path.write_text(json.dumps(cert, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(cert, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
