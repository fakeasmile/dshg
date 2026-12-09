r"""Cache *isolated* region encodings for strict binding.

Unlike ``build_region_cache.py`` (which pools contextualised token states from
the full sentence), here every region text is encoded on its own.  A concept
assigned to a region therefore cannot see tokens outside that region: this is
the locality condition the theory requires.

Outputs ``results/bcb/region_text_cache.npz`` and ``region_text_cache_meta.json``.

Run (local PLM is authorised):
    python scripts\build_region_text_cache.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_utils import REGIONS, build_role_span_map, masked_mean, region_texts  # noqa: E402
from xcbm_stage1 import load_json  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
CONCEPT_TRAIN = Path(
    r"D:\fscbm\data\processed\TOXICN\glm-4-9b-chat\concept_train_glm-4-9b-chat_v2_3level.json"
)
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--concept_train", type=Path, default=CONCEPT_TRAIN)
    p.add_argument("--state_train", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json")
    p.add_argument("--state_test", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json")
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "bcb")
    p.add_argument("--max_length", type=int, default=96)
    p.add_argument("--batch_size", type=int, default=16, help="samples per batch; 5 texts each")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def load_concept_map(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(r["content"]): np.asarray(r["concept"], dtype=np.float32)
        for r in data
        if str(r.get("content", "")) and isinstance(r.get("concept"), list)
    }


class RegionTextDataset(Dataset):
    def __init__(self, rows, concepts, role_map, tok, max_length: int):
        self.items: List[Tuple[List[str], int, np.ndarray]] = []
        self.tok = tok
        self.max_length = max_length
        for r in rows:
            content = str(r["content"])
            if content not in concepts:
                continue
            texts = region_texts(content, role_map.get(content, {"target": [], "argument": []}))
            self.items.append(([texts[name] for name in REGIONS], int(r["toxic"]), concepts[content]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        texts, label, concept = self.items[idx]
        encs = [
            self.tok(t, truncation=True, max_length=self.max_length, padding=False, return_token_type_ids=True)
            for t in texts
        ]
        return {
            "ids": [torch.tensor(e["input_ids"], dtype=torch.long) for e in encs],
            "mask": [torch.tensor(e["attention_mask"], dtype=torch.long) for e in encs],
            "tt": [torch.tensor(e.get("token_type_ids", [0] * len(e["input_ids"])), dtype=torch.long) for e in encs],
            "label": torch.tensor(label, dtype=torch.long),
            "concept": torch.tensor(concept, dtype=torch.float32),
        }


def collate(batch: List[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
    flat_ids, flat_mask, flat_tt = [], [], []
    for b in batch:
        flat_ids.extend(b["ids"])
        flat_mask.extend(b["mask"])
        flat_tt.extend(b["tt"])
    max_len = max(x.numel() for x in flat_ids)
    ids = torch.full((len(flat_ids), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(flat_ids), max_len), dtype=torch.long)
    tt = torch.zeros((len(flat_ids), max_len), dtype=torch.long)
    for i, (a, m, t) in enumerate(zip(flat_ids, flat_mask, flat_tt)):
        n = a.numel()
        ids[i, :n] = a
        mask[i, :n] = m
        tt[i, :n] = t
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "token_type_ids": tt,
        "label": torch.stack([b["label"] for b in batch]),
        "concept": torch.stack([b["concept"] for b in batch]),
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_json(args.train)
    if args.limit:
        rows = rows[: args.limit]
    concepts = load_concept_map(args.concept_train)
    role_map = build_role_span_map([args.state_train, args.state_test])
    tok = AutoTokenizer.from_pretrained(str(args.plm))
    ds = RegionTextDataset(rows, concepts, role_map, tok, args.max_length)
    print(f"rows={len(rows)} usable={len(ds)}", flush=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, tok.pad_token_id or 0),
    )

    model = AutoModel.from_pretrained(str(args.plm)).to(device).eval()
    pooled_chunks, concept_chunks, label_chunks, lens_chunks = [], [], [], []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="encode"):
        bsz = batch["label"].numel()
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        tt = batch["token_type_ids"].to(device)
        hidden = model(input_ids=ids, attention_mask=mask, token_type_ids=tt).last_hidden_state
        pooled = masked_mean(hidden, mask).view(bsz, len(REGIONS), -1)
        pooled_chunks.append(pooled.cpu().numpy())
        concept_chunks.append(batch["concept"].numpy())
        label_chunks.append(batch["label"].numpy())
        lens_chunks.append(mask.view(bsz, len(REGIONS), -1).sum(dim=-1).cpu().numpy())

    pooled_arr = np.concatenate(pooled_chunks, axis=0).astype(np.float32)
    concepts_arr = np.concatenate(concept_chunks, axis=0).astype(np.float32)
    labels_arr = np.concatenate(label_chunks, axis=0).astype(np.int64)
    lens_arr = np.concatenate(lens_chunks, axis=0).astype(np.int32)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "region_text_cache.npz",
        pooled=pooled_arr,
        concepts=concepts_arr,
        labels=labels_arr,
        lens=lens_arr,
    )
    meta = {"plm": str(args.plm), "max_length": args.max_length, "regions": REGIONS, "n": int(pooled_arr.shape[0])}
    (args.out_dir / "region_text_cache_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"saved pooled={pooled_arr.shape} lens_mean={lens_arr.mean(axis=0)}", flush=True)


if __name__ == "__main__":
    main()
