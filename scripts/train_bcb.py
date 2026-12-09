r"""Train a Bound Concept Bottleneck (BCB) on TOXICN.

Each of the 132 named concepts reads only its pre-selected minimal sufficient
region (target / argument / span / clause / sentence).  Optionally, a small
number of *completion concepts* are bound to a coarser region (clause or
sentence) to cover what the 132-concept set misses; they have no concept labels
and are trained by the task loss only.

The label head sees only concept probabilities: no residual path.

Outputs ``results/bcb/<tag>/`` with checkpoint, metrics and predictions.

Run (local PLM is authorised):
    python scripts\train_bcb.py --tag span --residual 0
    python scripts\train_bcb.py --tag span_res --residual 2 --residual_region clause
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_utils import REGIONS, build_role_span_map, build_token_masks, masked_mean  # noqa: E402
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
    p.add_argument("--regions", type=Path, default=WORKSPACE / "results" / "bcb" / "regions.json")
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "bcb")
    p.add_argument("--tag", type=str, default="span")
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
    p.add_argument("--residual", type=int, default=0, help="number of completion concepts")
    p.add_argument("--residual_region", choices=["clause", "sentence"], default="clause")
    p.add_argument("--dropout", type=float, default=0.1)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_concept_map(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(r["content"]): np.asarray(r["concept"], dtype=np.float32)
        for r in data
        if str(r.get("content", "")) and isinstance(r.get("concept"), list)
    }


class BCBDataset(Dataset):
    def __init__(self, rows, concepts, role_map, tok, max_length: int):
        self.items: List[Tuple[str, int, np.ndarray, Dict[str, np.ndarray]]] = []
        self.max_length = max_length
        for r in rows:
            content = str(r["content"])
            if content not in concepts:
                continue
            enc = tok(content, truncation=True, max_length=max_length, padding=False, return_offsets_mapping=True)
            masks = build_token_masks(content, enc["offset_mapping"], role_map.get(content, {"target": [], "argument": []}))
            self.items.append((content, int(r["toxic"]), concepts[content], masks))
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


class BCB(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        hidden: int,
        assignment: List[int],
        n_regions: int,
        n_residual: int = 0,
        residual_region: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = backbone
        self.assignment = torch.tensor(assignment, dtype=torch.long)
        self.n_concepts = len(assignment)
        self.n_residual = n_residual
        self.residual_region = residual_region
        self.concept_w = nn.Parameter(torch.randn(self.n_concepts, hidden) * 0.02)
        self.concept_b = nn.Parameter(torch.zeros(self.n_concepts))
        if n_residual > 0:
            self.residual_w = nn.Parameter(torch.randn(n_residual, hidden) * 0.02)
            self.residual_b = nn.Parameter(torch.zeros(n_residual))
        self.label = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.n_concepts + n_residual, 2))

    def forward(self, **batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch.get("token_type_ids"),
        )
        h = out.last_hidden_state
        masks = batch["masks"] * batch["attention_mask"].unsqueeze(1)
        pooled = torch.stack([masked_mean(h, masks[:, r, :]) for r in range(len(REGIONS))], dim=1)  # B,R,D
        assignment = self.assignment.to(pooled.device)
        picked = pooled[:, assignment, :]  # B,K,D
        c_logits = torch.einsum("bkd,kd->bk", picked, self.concept_w) + self.concept_b
        if self.n_residual > 0:
            res_pool = pooled[:, self.residual_region, :]
            r_logits = res_pool @ self.residual_w.T + self.residual_b
            c_logits = torch.cat([c_logits, r_logits], dim=1)
        c = torch.sigmoid(c_logits)
        y_logits = self.label(c)
        return {"logits": y_logits, "c": c, "c_logits": c_logits, "pooled": pooled}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, n_named: int) -> Dict[str, Any]:
    model.eval()
    ys, ps, cs, cts, exprs = [], [], [], [], []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="eval"):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        ps.extend(torch.softmax(out["logits"], -1)[:, 1].cpu().tolist())
        ys.extend(batch["label"].cpu().tolist())
        cs.append(out["c"][:, :n_named].cpu().numpy())
        cts.append(batch["concept"].cpu().numpy())
    y = np.asarray(ys)
    p = np.asarray(ps)
    c = np.concatenate(cs, axis=0)
    ct = np.concatenate(cts, axis=0)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
        "auc": float(roc_auc_score(y, p)),
        "concept_mae": float(np.abs(c - ct).mean()),
        "y": y,
        "p": p,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    regions = json.loads(args.regions.read_text(encoding="utf-8"))
    assignment = [REGIONS.index(r) for r in regions["assignment"]]
    residual_region = REGIONS.index(args.residual_region)

    train_rows_all = load_json(args.train)
    train_rows, val_rows = split_train_val(train_rows_all, args.val_ratio, args.seed)
    test_rows = load_json(args.test)
    concept_train = load_concept_map(args.concept_train)
    concept_test = load_concept_map(args.concept_test)
    role_map = build_role_span_map([WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json", WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json"])
    print(f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} assignment={ {REGIONS[i]: assignment.count(i) for i in set(assignment)} }", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.plm))
    train_ds = BCBDataset(train_rows, concept_train, role_map, tok, args.max_length)
    val_ds = BCBDataset(val_rows, concept_train, role_map, tok, args.max_length)
    test_ds = BCBDataset(test_rows, concept_test, role_map, tok, args.max_length)
    collate = make_collate(tok)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate)

    base = AutoModel.from_pretrained(str(args.plm))
    model = BCB(
        base,
        base.config.hidden_size,
        assignment,
        n_regions=len(REGIONS),
        n_residual=args.residual,
        residual_region=residual_region,
        dropout=args.dropout,
    ).to(device)
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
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
            loss_c = bce(out["c_logits"][:, : len(assignment)], batch["concept"])
            loss_y = nn.functional.cross_entropy(out["logits"], batch["label"])
            loss = args.concept_weight * loss_c + loss_y
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.item())
        val = evaluate(model, val_loader, device, len(assignment))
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
            best = (val["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch)

    assert best[1] is not None
    out_dir = args.out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best[1], "epoch": best[2], "args": vars(args), "assignment": assignment}, out_dir / "best.pt")
    model.load_state_dict(best[1])
    val = evaluate(model, val_loader, device, len(assignment))
    test = evaluate(model, test_loader, device, len(assignment))

    def dump(path: Path, rows, res):
        with open(path, "w", encoding="utf-8") as f:
            for r, y, p in zip(rows, res["y"], res["p"]):
                f.write(json.dumps({"content": str(r["content"]), "label": int(y), "prob": float(p)}, ensure_ascii=False) + "\n")

    dump(out_dir / "val_predictions.jsonl", val_rows, val)
    dump(out_dir / "test_predictions.jsonl", test_rows, test)
    metrics = {
        "tag": args.tag,
        "best_epoch": best[2],
        "assignment_counts": {REGIONS[i]: assignment.count(i) for i in sorted(set(assignment))},
        "residual": args.residual,
        "residual_region": args.residual_region,
        "val": {k: v for k, v in val.items() if k not in {"y", "p"}},
        "test": {k: v for k, v in test.items() if k not in {"y", "p"}},
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
