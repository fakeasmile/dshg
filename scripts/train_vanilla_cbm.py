r"""Train a vanilla text CBM (C3M/CB-LLM style) on TOXICN's 132 adjective concepts.

The point is a *diagnostic baseline*: a sentence-level concept bottleneck with no
span supervision.  It reads the whole sentence through [CLS], predicts the 132
concept scores, and the label head sees only those concept probabilities.

Outputs ``results/vanilla_cbm/`` with the checkpoint, metrics and predictions.

Run (local PLM is authorised):
    python scripts\train_vanilla_cbm.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import load_json, split_train_val  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
CONCEPT_TRAIN = Path(
    r"D:\fscbm\data\processed\TOXICN\glm-4-9b-chat\concept_train_glm-4-9b-chat_v2_3level.json"
)
CONCEPT_TEST = Path(
    r"D:\fscbm\data\processed\TOXICN\glm-4-9b-chat\concept_test_glm-4-9b-chat_v2_3level.json"
)
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--test", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "test.json")
    p.add_argument("--concept_train", type=Path, default=CONCEPT_TRAIN)
    p.add_argument("--concept_test", type=Path, default=CONCEPT_TEST)
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "vanilla_cbm")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--concept_weight", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_concept_map(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, np.ndarray] = {}
    for r in data:
        content = str(r.get("content", ""))
        vec = r.get("concept")
        if content and isinstance(vec, list) and vec:
            out[content] = np.asarray(vec, dtype=np.float32)
    return out


class CBMDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], concepts: Dict[str, np.ndarray], tok: Any, max_length: int):
        self.rows = []
        for r in rows:
            content = str(r["content"])
            if content not in concepts:
                continue
            self.rows.append((content, int(r["toxic"]), concepts[content]))
        self.tok = tok
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        content, label, concept = self.rows[idx]
        enc = self.tok(
            content,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_token_type_ids=True,
        )
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "token_type_ids": torch.tensor(enc.get("token_type_ids", [0] * len(enc["input_ids"])), dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
            "concepts": torch.tensor(concept, dtype=torch.float32),
        }


def make_collate(tok: Any):
    def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(b["input_ids"].numel() for b in batch)
        out: Dict[str, torch.Tensor] = {}
        for key in ["input_ids", "attention_mask", "token_type_ids"]:
            pad = tok.pad_token_id if key == "input_ids" else 0
            out[key] = torch.zeros(len(batch), max_len, dtype=torch.long)
            for i, b in enumerate(batch):
                n = b[key].numel()
                out[key][i, :n] = b[key]
                if key == "attention_mask":
                    out[key][i, n:] = 0
                else:
                    out[key][i, n:] = pad
        out["labels"] = torch.stack([b["labels"] for b in batch])
        out["concepts"] = torch.stack([b["concepts"] for b in batch])
        return out

    return collate


class VanillaCBM(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int, n_concepts: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.concept = nn.Linear(hidden, n_concepts)
        self.label = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_concepts, 2),
        )

    def forward(self, **batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch.get("token_type_ids"),
        )
        h = out.last_hidden_state[:, 0, :]
        c_logits = self.concept(h)
        c = torch.sigmoid(c_logits)
        y_logits = self.label(c)
        return {"logits": y_logits, "c": c, "c_logits": c_logits}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, Any]:
    model.eval()
    ys: List[int] = []
    ps: List[float] = []
    cs: List[np.ndarray] = []
    cts: List[np.ndarray] = []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="eval"):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        ps.extend(torch.softmax(out["logits"], -1)[:, 1].cpu().tolist())
        ys.extend(batch["labels"].cpu().tolist())
        cs.append(out["c"].cpu().numpy())
        cts.append(batch["concepts"].cpu().numpy())
    c = np.concatenate(cs, axis=0)
    ct = np.concatenate(cts, axis=0)
    y = np.asarray(ys)
    p = np.asarray(ps)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
        "auc": float(roc_auc_score(y, p)),
        "concept_mae": float(mean_absolute_error(ct, c)),
        "y": y,
        "p": p,
        "c": c,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows_all = load_json(args.train)
    train_rows, val_rows = split_train_val(train_rows_all, args.val_ratio, args.seed)
    test_rows = load_json(args.test)
    concept_train = load_concept_map(args.concept_train)
    concept_test = load_concept_map(args.concept_test)
    print(
        f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} "
        f"concept_cov_train={sum(str(r['content']) in concept_train for r in train_rows)}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(str(args.plm))
    train_ds = CBMDataset(train_rows, concept_train, tok, args.max_length)
    val_ds = CBMDataset(val_rows, concept_train, tok, args.max_length)
    test_ds = CBMDataset(test_rows, concept_test, tok, args.max_length)
    collate = make_collate(tok)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate)

    base = AutoModel.from_pretrained(str(args.plm))
    model = VanillaCBM(base, base.config.hidden_size, n_concepts=132, dropout=args.dropout).to(device)
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.concept.parameters()) + list(model.label.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup_ratio), total_steps)

    bce = nn.BCEWithLogitsLoss()
    best = (-1.0, None, None)
    history: List[Dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, leave=False, mininterval=2.0, desc=f"epoch {epoch}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss_c = bce(out["c_logits"], batch["concepts"])
            loss_y = nn.functional.cross_entropy(out["logits"], batch["labels"])
            loss = args.concept_weight * loss_c + loss_y
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.item())
        val = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "val_auc": val["auc"],
            "val_concept_mae": val["concept_mae"],
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if val["macro_f1"] > best[0]:
            best = (
                val["macro_f1"],
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                epoch,
            )

    assert best[1] is not None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best[1], "epoch": best[2], "args": vars(args)}, args.out_dir / "best.pt")
    model.load_state_dict(best[1])
    val = evaluate(model, val_loader, device)
    test = evaluate(model, test_loader, device)

    def dump_predictions(path: Path, rows: List[Dict[str, Any]], res: Dict[str, Any]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r, y, p in zip(rows, res["y"], res["p"]):
                f.write(json.dumps({"content": str(r["content"]), "label": int(y), "prob": float(p)}, ensure_ascii=False) + "\n")

    dump_predictions(args.out_dir / "val_predictions.jsonl", val_rows, val)
    dump_predictions(args.out_dir / "test_predictions.jsonl", test_rows, test)
    metrics = {
        "best_epoch": best[2],
        "val": {k: v for k, v in val.items() if k not in {"y", "p", "c"}},
        "test": {k: v for k, v in test.items() if k not in {"y", "p", "c"}},
        "history": history,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
