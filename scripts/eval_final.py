r"""Final held-out test evaluation for a saved X-CBM checkpoint.

The official test set is evaluated once.  The threshold is taken from the
validation run and passed explicitly; no test labels are used for selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import XCBM, metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--test", type=Path, default=Path("data/raw/TOXICN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out_dir", type=Path, default=Path("results/final"))
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--uniform_gate", action="store_true")
    return p.parse_args()


class DS(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tok, max_length: int):
        self.rows = rows
        self.tok = tok
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.rows[i]
        enc = self.tok(str(r["content"]), truncation=True, max_length=self.max_length, padding=False)
        item = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}
        item["label"] = torch.tensor(int(r["toxic"]), dtype=torch.long)
        return item


def collate(batch: List[Dict[str, Any]], tok) -> Dict[str, torch.Tensor]:
    keys = ["input_ids", "attention_mask"]
    if "token_type_ids" in batch[0]:
        keys.append("token_type_ids")
    feats = [{k: b[k].tolist() for k in keys} for b in batch]
    out = tok.pad(feats, padding=True, return_tensors="pt")
    out["label"] = torch.stack([b["label"] for b in batch])
    return out


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cargs = ckpt["args"]
    tok = AutoTokenizer.from_pretrained(str(args.model_path))
    base = AutoModel.from_pretrained(str(args.model_path))
    model = XCBM(
        base,
        base.config.hidden_size,
        int(cargs["K"]),
        int(cargs["R"]),
        use_residual=not bool(cargs.get("no_residual", False)),
        evidence_only=bool(cargs.get("evidence_only", False)),
        use_aux=float(cargs.get("aux_weight", 0.0)) > 0,
        topic_conditioned=bool(cargs.get("topic_conditioned", False)),
        topic_experts=bool(cargs.get("topic_experts", False)),
        uniform_subspaces=bool(cargs.get("uniform_subspaces", False)),
        n_subspaces=int(cargs.get("n_subspaces", 4)),
        n_heads=int(cargs.get("n_heads", 1)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if args.uniform_gate and hasattr(model, "topic_gate"):
        with torch.no_grad():
            model.topic_gate.weight.zero_()
            model.topic_gate.bias.zero_()
    print(f"loaded {args.ckpt} epoch={ckpt.get('epoch')} device={device}")

    with open(args.test, "r", encoding="utf-8") as f:
        rows = json.load(f)
    loader = DataLoader(
        DS(rows, tok, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, tok),
        num_workers=0,
        pin_memory=True,
    )
    ys: List[int] = []
    ps: List[float] = []
    for batch in loader:
        labels = batch.pop("label")
        batch = {k: v.to(device) for k, v in batch.items()}
        dummy = torch.zeros_like(batch["input_ids"], dtype=torch.float32)
        has = torch.zeros(batch["input_ids"].size(0), dtype=torch.float32, device=device)
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch.get("token_type_ids"),
            span_mask=dummy,
            has_span=has,
        )
        p = torch.softmax(out["logits_c"], dim=-1)[:, 1]
        ys.extend(labels.tolist())
        ps.extend(p.float().cpu().tolist())
    m = metrics(ys, ps, args.threshold)
    m["threshold_0.5"] = metrics(ys, ps, 0.5)
    m["checkpoint_epoch"] = int(ckpt.get("epoch", -1))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    with open(args.out_dir / "test_predictions.jsonl", "w", encoding="utf-8") as f:
        for r, y, p in zip(rows, ys, ps):
            f.write(json.dumps({"content": r["content"], "label": y, "prob": p}, ensure_ascii=False) + "\n")
    print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
