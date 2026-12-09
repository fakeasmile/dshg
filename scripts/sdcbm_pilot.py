r"""Pilot: Seed+Discover CBM on TOXICN.

Stage 1  train a seed CBM (16 named concepts) with a residual path; measure how
         much label information the residual still carries (completeness gap).
Stage 2  cluster the residual representation, turn each cluster into a new
         concept (linear probe), add it to the bottleneck, retrain without a
         residual path, and re-measure the gap.

Outputs ``results/sdcbm/pilot.json``.

Run (local PLM is authorised):
    python scripts\sdcbm_pilot.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import load_json, split_train_val  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
CONCEPT_TRAIN = Path(
    r"D:\fscbm\data\processed\TOXICN\glm-4-9b-chat\concept_train_glm-4-9b-chat_v2_3level.json"
)
ADJ_CSV = Path(r"D:\fscbm\data\raw\adjective\toxic_adjectives_v2.csv")
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--concept_train", type=Path, default=CONCEPT_TRAIN)
    p.add_argument("--adj_csv", type=Path, default=ADJ_CSV)
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--out_dir", type=Path, default=WORKSPACE / "results" / "sdcbm")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n_seeds", type=int, default=16)
    p.add_argument("--n_discover", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--retrain_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--concept_weight", type=float, default=0.5)
    p.add_argument("--R", type=int, default=64)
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


def load_adjectives(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class CBMDataset(Dataset):
    def __init__(self, rows, concepts, tok, max_length: int):
        self.items = []
        for r in rows:
            content = str(r["content"])
            if content not in concepts:
                continue
            self.items.append((content, int(r["toxic"]), concepts[content]))
        self.tok = tok
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        content, label, concept = self.items[idx]
        enc = self.tok(content, truncation=True, max_length=self.max_length, padding=False, return_token_type_ids=True)
        n = len(enc["input_ids"])
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "token_type_ids": torch.tensor(enc.get("token_type_ids", [0] * n), dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
            "concept": torch.tensor(concept, dtype=torch.float32),
        }


def collate(batch, pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(b["input_ids"].numel() for b in batch)
    out: Dict[str, torch.Tensor] = {}
    for key in ["input_ids", "attention_mask", "token_type_ids"]:
        out[key] = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, b in enumerate(batch):
            n = b[key].numel()
            out[key][i, :n] = b[key]
    out["label"] = torch.stack([b["label"] for b in batch])
    out["concept"] = torch.stack([b["concept"] for b in batch])
    return out


class SDCBM(nn.Module):
    def __init__(self, backbone, hidden: int, n_concepts: int, R: int = 64, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.concept = nn.Linear(hidden, n_concepts)
        self.label_c = nn.Linear(n_concepts, 2)
        self.residual = nn.Sequential(nn.Linear(hidden, R), nn.GELU(), nn.Dropout(dropout))
        self.label_r = nn.Linear(R, 2)

    def forward(self, **batch) -> Dict[str, torch.Tensor]:
        out = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch.get("token_type_ids"),
        )
        h = out.last_hidden_state[:, 0, :]
        c = torch.sigmoid(self.concept(h))
        y_c = self.label_c(c)
        r = self.residual(h)
        y_r = self.label_r(r)
        return {"h": h, "c": c, "y_c": y_c, "r": r, "y_r": y_r}


@torch.no_grad()
def infer(model: SDCBM, loader: DataLoader, device: str) -> Dict[str, np.ndarray]:
    model.eval()
    hs, cs, rs, ycs, yrs, ys = [], [], [], [], [], []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="infer"):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        hs.append(out["h"].cpu().numpy())
        cs.append(out["c"].cpu().numpy())
        rs.append(out["r"].cpu().numpy())
        ycs.append(torch.softmax(out["y_c"], -1)[:, 1].cpu().numpy())
        yrs.append(torch.softmax(out["y_r"], -1)[:, 1].cpu().numpy())
        ys.append(batch["label"].cpu().numpy())
    return {
        "h": np.concatenate(hs),
        "c": np.concatenate(cs),
        "r": np.concatenate(rs),
        "p_c": np.concatenate(ycs),
        "p_r": np.concatenate(yrs),
        "y": np.concatenate(ys),
    }


def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan"),
    }


def train_model(model, train_loader, val_loader, device, epochs, lr, head_lr, concept_weight, n_supervised, tag) -> None:
    opt = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": lr},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")], "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    total = max(1, len(train_loader) * epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.06), total)
    bce = nn.BCEWithLogitsLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, leave=False, mininterval=2.0, desc=f"{tag} {epoch}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = nn.functional.cross_entropy(out["y_c"], batch["label"])
            loss = loss + nn.functional.cross_entropy(out["y_r"], batch["label"])
            if n_supervised > 0:
                loss = loss + concept_weight * bce(out["c"][:, :n_supervised], batch["concept"][:, :n_supervised])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.item())
    model.eval()


def residual_probe_auc(r_train: np.ndarray, y_train: np.ndarray, r_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
    sc = StandardScaler().fit(r_train)
    clf = LogisticRegression(max_iter=2000, C=0.5)
    clf.fit(sc.transform(r_train), y_train)
    p = clf.predict_proba(sc.transform(r_val))[:, 1]
    return {"auc": float(roc_auc_score(y_val, p)), "acc": float(accuracy_score(y_val, (p >= 0.5).astype(int)))}


def nec(y: np.ndarray, p: np.ndarray) -> int:
    """Smallest k (after sorting concepts by deletion effect) is approximated later."""
    return 0


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_json(args.train)
    train_rows, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    concept_map = load_concept_map(args.concept_train)
    adjectives = load_adjectives(args.adj_csv)

    # ---- seed selection: high AUC + low correlation ----
    X = np.stack([concept_map[str(r["content"])] for r in train_rows if str(r["content"]) in concept_map])
    y = np.asarray([int(r["toxic"]) for r in train_rows if str(r["content"]) in concept_map])
    aucs = []
    for j in range(X.shape[1]):
        try:
            aucs.append(float(roc_auc_score(y, X[:, j])))
        except ValueError:
            aucs.append(0.5)
    aucs = np.asarray(aucs)
    order = np.argsort(-aucs)
    corr = np.corrcoef(X.T)
    seeds: List[int] = []
    for j in order:
        if all(abs(corr[j, k]) < 0.7 for k in seeds):
            seeds.append(int(j))
        if len(seeds) >= args.n_seeds:
            break
    print("seeds", [(j, adjectives[j]["adjective"], round(aucs[j], 3)) for j in seeds], flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.plm))
    train_ds = CBMDataset(train_rows, concept_map, tok, args.max_length)
    val_ds = CBMDataset(val_rows, concept_map, tok, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id or 0))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_token_id or 0))

    base = AutoModel.from_pretrained(str(args.plm))
    model = SDCBM(base, base.config.hidden_size, n_concepts=len(seeds), R=args.R).to(device)
    train_model(model, train_loader, val_loader, device, args.epochs, args.lr, args.head_lr, args.concept_weight, len(seeds), "seed")
    val = infer(model, val_loader, device)
    train = infer(model, train_loader, device)
    res = {
        "seeds": [int(j) for j in seeds],
        "seed_names": [adjectives[j]["adjective"] for j in seeds],
        "seed_only": {
            "concept_only": metrics(val["y"], val["p_c"]),
            "residual_only": metrics(val["y"], val["p_r"]),
            "full": metrics(val["y"], (val["p_c"] + val["p_r"]) / 2),
            "residual_probe": residual_probe_auc(train["r"], train["y"], val["r"], val["y"]),
        },
    }
    print(json.dumps(res["seed_only"], ensure_ascii=False, indent=2), flush=True)

    # ---- discovery: cluster residual, probe clusters on h ----
    sc_r = StandardScaler().fit(train["r"])
    km = KMeans(n_clusters=args.n_discover, random_state=0, n_init=10)
    clusters = km.fit_predict(sc_r.transform(train["r"]))
    sc_h = StandardScaler().fit(train["h"])
    probes = []
    for k in range(args.n_discover):
        members = (clusters == k).astype(int)
        if members.sum() < 20:
            continue
        clf = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
        clf.fit(sc_h.transform(train["h"]), members)
        w = clf.coef_[0] / max(1e-6, np.linalg.norm(clf.coef_[0]))
        b = float(clf.intercept_[0])
        probes.append((w.astype(np.float32), b))
    print(f"discovered {len(probes)} cluster probes", flush=True)

    # ---- retrain with seeds + discovered concepts (no residual path at inference) ----
    n_total = len(seeds) + len(probes)
    model2 = SDCBM(base, base.config.hidden_size, n_concepts=n_total, R=args.R).to(device)
    model2.backbone.load_state_dict(model.backbone.state_dict())
    with torch.no_grad():
        model2.concept.weight[: len(seeds)].copy_(model.concept.weight)
        model2.concept.bias[: len(seeds)].copy_(model.concept.bias)
        model2.label_c.weight[:, : len(seeds)].copy_(model.label_c.weight)
        model2.label_c.bias.copy_(model.label_c.bias)
        model2.residual.load_state_dict(model.residual.state_dict())
        model2.label_r.load_state_dict(model.label_r.state_dict())
        for i, (w, b) in enumerate(probes):
            model2.concept.weight[len(seeds) + i].copy_(torch.tensor(w))
            model2.concept.bias[len(seeds) + i].fill_(b)
    train_model(model2, train_loader, val_loader, device, args.retrain_epochs, args.lr, args.head_lr, args.concept_weight, len(seeds), "discover")
    val2 = infer(model2, val_loader, device)
    train2 = infer(model2, train_loader, device)
    res["seed_plus_discover"] = {
        "n_concepts": n_total,
        "concept_only": metrics(val2["y"], val2["p_c"]),
        "full": metrics(val2["y"], (val2["p_c"] + val2["p_r"]) / 2),
        "residual_probe": residual_probe_auc(train2["r"], train2["y"], val2["r"], val2["y"]),
    }
    print(json.dumps(res["seed_plus_discover"], ensure_ascii=False, indent=2), flush=True)
    (args.out_dir / "pilot.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_dir / 'pilot.json'}", flush=True)


if __name__ == "__main__":
    main()
