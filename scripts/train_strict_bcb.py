r"""Strictly bound concept bottleneck: every concept reads an isolated region.

Two concept sources:

  latent : K concept slots trained by the task loss only; no concept labels.
           Each slot is assigned to a region (span / clause / sentence) and
           reads that region's isolated encoding.
  named  : the 132 adjective concepts with concept-label supervision; each
           concept reads its pre-selected region.

Because region texts are encoded independently, a concept cannot see tokens
outside its region.  This is the locality condition the theory requires.

Outputs ``results/bcb_strict/<tag>/``.

Run (local PLM is authorised):
    python scripts\train_strict_bcb.py --tag latent_span --concept_source latent --assignment span
    python scripts\train_strict_bcb.py --tag named_strict --concept_source named --assignment results\bcb\regions_strict.json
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
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_region_text_cache import RegionTextDataset, collate as region_collate, load_concept_map  # noqa: E402
from region_utils import REGIONS, build_role_span_map, masked_mean  # noqa: E402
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
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "bcb_strict")
    p.add_argument("--tag", type=str, default="latent_span")
    p.add_argument("--concept_source", choices=["latent", "named"], default="latent")
    p.add_argument("--assignment", type=str, default="span", help="span | sentence | clause | mixed | path to regions json")
    p.add_argument("--n_concepts", type=int, default=132)
    p.add_argument("--n_sentence", type=int, default=0, help="mixed: number of sentence-bound slots")
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--concept_weight", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--pool", choices=["mean", "cls"], default="mean")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_assignment(args: argparse.Namespace) -> List[int]:
    if args.assignment in REGIONS:
        return [REGIONS.index(args.assignment)] * args.n_concepts
    if args.assignment == "mixed":
        n_sent = min(args.n_sentence, args.n_concepts)
        return [REGIONS.index("span")] * (args.n_concepts - n_sent) + [REGIONS.index("sentence")] * n_sent
    path = Path(args.assignment)
    data = json.loads(path.read_text(encoding="utf-8"))
    names = data["assignment"] if isinstance(data, dict) else data
    return [REGIONS.index(n) for n in names]


class StrictBCB(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int, assignment: List[int], dropout: float = 0.1, pool: str = "mean"):
        super().__init__()
        self.backbone = backbone
        self.assignment = torch.tensor(assignment, dtype=torch.long)
        self.n_concepts = len(assignment)
        self.pool = pool
        self.concept_w = nn.Parameter(torch.randn(self.n_concepts, hidden) * 0.02)
        self.concept_b = nn.Parameter(torch.zeros(self.n_concepts))
        self.label = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.n_concepts, 2))

    def forward(self, bsz: int, **batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch.get("token_type_ids"),
        )
        if self.pool == "cls":
            pooled = out.last_hidden_state[:, 0, :].view(bsz, len(REGIONS), -1)
        else:
            pooled = masked_mean(out.last_hidden_state, batch["attention_mask"]).view(bsz, len(REGIONS), -1)
        picked = pooled[:, self.assignment.to(pooled.device), :]
        c_logits = torch.einsum("bkd,kd->bk", picked, self.concept_w) + self.concept_b
        c = torch.sigmoid(c_logits)
        return {"logits": self.label(c), "c": c, "c_logits": c_logits}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, named: bool) -> Dict[str, Any]:
    model.eval()
    ys, ps, cs, cts = [], [], [], []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="eval"):
        bsz = batch["label"].numel()
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(bsz=bsz, **batch)
        ps.extend(torch.softmax(out["logits"], -1)[:, 1].cpu().tolist())
        ys.extend(batch["label"].cpu().tolist())
        if named:
            cs.append(out["c"].cpu().numpy())
            cts.append(batch["concept"].cpu().numpy())
    y = np.asarray(ys)
    p = np.asarray(ps)
    res = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
        "auc": float(roc_auc_score(y, p)),
        "y": y,
        "p": p,
    }
    if named and cs:
        res["concept_mae"] = float(np.abs(np.concatenate(cs, axis=0) - np.concatenate(cts, axis=0)).mean())
    return res


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assignment = resolve_assignment(args)

    train_rows_all = load_json(args.train)
    train_rows, val_rows = split_train_val(train_rows_all, args.val_ratio, args.seed)
    test_rows = load_json(args.test)
    concept_train = load_concept_map(args.concept_train)
    concept_test = load_concept_map(args.concept_test)
    role_map = build_role_span_map([WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json", WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json"])

    tok = AutoTokenizer.from_pretrained(str(args.plm))
    train_ds = RegionTextDataset(train_rows, concept_train, role_map, tok, args.max_length)
    val_ds = RegionTextDataset(val_rows, concept_train, role_map, tok, args.max_length)
    test_ds = RegionTextDataset(test_rows, concept_test, role_map, tok, args.max_length)
    pad_id = tok.pad_token_id or 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: region_collate(b, pad_id))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=lambda b: region_collate(b, pad_id))
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=lambda b: region_collate(b, pad_id))

    base = AutoModel.from_pretrained(str(args.plm))
    model = StrictBCB(base, base.config.hidden_size, assignment, dropout=args.dropout, pool=args.pool).to(device)
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}],
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup_ratio), total_steps)
    bce = nn.BCEWithLogitsLoss()

    named = args.concept_source == "named"
    best = (-1.0, None, None)
    history: List[Dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, leave=False, mininterval=2.0, desc=f"epoch {epoch}"):
            bsz = batch["label"].numel()
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(bsz=bsz, **batch)
            loss_y = nn.functional.cross_entropy(out["logits"], batch["label"])
            loss = loss_y
            if named:
                loss = loss + args.concept_weight * bce(out["c_logits"], batch["concept"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.item())
        val = evaluate(model, val_loader, device, named)
        row = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "val_auc": val["auc"],
        }
        if named and "concept_mae" in val:
            row["val_concept_mae"] = val["concept_mae"]
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if val["macro_f1"] > best[0]:
            best = (val["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch)

    assert best[1] is not None
    out_dir = args.out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best[1], "epoch": best[2], "args": vars(args), "assignment": assignment}, out_dir / "best.pt")
    model.load_state_dict(best[1])
    val = evaluate(model, val_loader, device, named)
    test = evaluate(model, test_loader, device, named)

    def dump(path: Path, rows, res):
        with open(path, "w", encoding="utf-8") as f:
            for r, y, p in zip(rows, res["y"], res["p"]):
                f.write(json.dumps({"content": str(r["content"]), "label": int(y), "prob": float(p)}, ensure_ascii=False) + "\n")

    dump(out_dir / "val_predictions.jsonl", val_rows, val)
    dump(out_dir / "test_predictions.jsonl", test_rows, test)
    metrics = {
        "tag": args.tag,
        "concept_source": args.concept_source,
        "assignment_counts": {REGIONS[i]: assignment.count(i) for i in sorted(set(assignment))},
        "best_epoch": best[2],
        "val": {k: v for k, v in val.items() if k not in {"y", "p"}},
        "test": {k: v for k, v in test.items() if k not in {"y", "p"}},
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
