r"""Cache frozen-PLM pooled representations for the three region types.

For every training example we tokenise once, build token masks for
``span`` / ``clause`` / ``sentence``, encode with a frozen RoBERTa, and store the
masked-mean representation of each region.  Concept-region selection then runs
on these cached vectors (fast, no GPU in the selection step).

Outputs ``results/bcb/region_cache.npz`` and ``region_cache_meta.json``.

Run (local PLM is authorised):
    python scripts\build_region_cache.py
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
from region_utils import REGIONS, build_role_span_map, build_token_masks, masked_mean  # noqa: E402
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
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def load_concept_map(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, np.ndarray] = {}
    for r in data:
        content = str(r.get("content", ""))
        vec = r.get("concept")
        if content and isinstance(vec, list) and vec:
            out[content] = np.asarray(vec, dtype=np.float32)
    return out


class RegionDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], concepts: Dict[str, np.ndarray], role_map, tok, max_length: int):
        self.items: List[Tuple[str, int, np.ndarray, Dict[str, np.ndarray]]] = []
        self.max_length = max_length
        for r in rows:
            content = str(r["content"])
            if content not in concepts:
                continue
            enc = tok(content, truncation=True, max_length=max_length, padding=False, return_offsets_mapping=True)
            roles = role_map.get(content, {"target": [], "argument": []})
            masks = build_token_masks(content, enc["offset_mapping"], roles)
            self.items.append(
                (
                    content,
                    int(r["toxic"]),
                    concepts[content],
                    masks,
                )
            )
        self.tok = tok

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        content, label, concept, masks = self.items[idx]
        enc = self.tok(content, truncation=True, max_length=self.max_length, padding=False, return_token_type_ids=True)
        n = len(enc["input_ids"])
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "token_type_ids": torch.tensor(enc.get("token_type_ids", [0] * n), dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
            "concept": torch.tensor(concept, dtype=torch.float32),
            "masks": torch.tensor(np.stack([masks[r][:n] for r in REGIONS], axis=0), dtype=torch.float32),
        }


def make_collate(tok: Any):
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(b["input_ids"].numel() for b in batch)
        out: Dict[str, torch.Tensor] = {}
        for key in ["input_ids", "attention_mask", "token_type_ids"]:
            out[key] = torch.zeros(len(batch), max_len, dtype=torch.long)
            for i, b in enumerate(batch):
                n = b[key].numel()
                out[key][i, :n] = b[key]
        out["label"] = torch.stack([b["label"] for b in batch])
        out["concept"] = torch.stack([b["concept"] for b in batch])
        out["masks"] = torch.zeros(len(batch), len(REGIONS), max_len, dtype=torch.float32)
        for i, b in enumerate(batch):
            n = b["masks"].shape[1]
            out["masks"][i, :, :n] = b["masks"]
        return out

    return collate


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
    ds = RegionDataset(rows, concepts, role_map, tok, args.max_length)
    print(f"rows={len(rows)} usable={len(ds)}", flush=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=make_collate(tok))

    model = AutoModel.from_pretrained(str(args.plm)).to(device).eval()
    pooled_chunks: List[np.ndarray] = []
    concept_chunks: List[np.ndarray] = []
    label_chunks: List[np.ndarray] = []
    lens_chunks: List[np.ndarray] = []
    contents: List[str] = []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="encode"):
        contents.extend([ds.items[i][0] for i in range(len(contents), len(contents) + len(batch["label"]))])
        label_chunks.append(batch["label"].numpy())
        concept_chunks.append(batch["concept"].numpy())
        batch_dev = {k: v.to(device) for k, v in batch.items() if k in {"input_ids", "attention_mask", "token_type_ids"}}
        hidden = model(**batch_dev).last_hidden_state
        masks = batch["masks"].to(device) * batch["attention_mask"].unsqueeze(1).to(device)
        pooled = torch.stack([masked_mean(hidden, masks[:, r, :]) for r in range(len(REGIONS))], dim=1)
        pooled_chunks.append(pooled.cpu().numpy())
        lens_chunks.append(masks.sum(dim=-1).cpu().numpy())

    pooled_arr = np.concatenate(pooled_chunks, axis=0).astype(np.float32)
    concepts_arr = np.concatenate(concept_chunks, axis=0).astype(np.float32)
    labels_arr = np.concatenate(label_chunks, axis=0).astype(np.int64)
    lens_arr = np.concatenate(lens_chunks, axis=0).astype(np.int32)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "region_cache.npz",
        pooled=pooled_arr,
        concepts=concepts_arr,
        labels=labels_arr,
        lens=lens_arr,
    )
    meta = {
        "plm": str(args.plm),
        "max_length": args.max_length,
        "regions": REGIONS,
        "n": int(pooled_arr.shape[0]),
        "contents": contents,
    }
    (args.out_dir / "region_cache_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"saved pooled={pooled_arr.shape} concepts={concepts_arr.shape} lens_mean={lens_arr.mean(axis=0)}", flush=True)


if __name__ == "__main__":
    main()
