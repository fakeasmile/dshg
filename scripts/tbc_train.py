"""TBC: text bottleneck with explicit concept supports (main training entry).

Three concept-support modes share one backbone and one linear head:

  isolate     each concept reads exactly one clause; that clause is encoded
              alone, so the support is exact and certifiable
  contextual  the same clause-level readout, but the clause vector is pooled
              from a full-text encoding (support is not exact: context leaks in)
  global      each concept attends over the whole text (no declared support)

The head sees only concept values (plus, optionally, the 132 frozen LLM
adjective scores as extra sentence-level concepts).

Usage:
    python scripts/tbc_train.py --mode isolate --backbone roberta --epochs 6
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SPLIT_RE = re.compile(r"[闁挎稑琚埀顒€鍋婄槐鎺楁晬閻曞倻骞㈤柕?.!?;\n\r]+")
MAX_CLAUSES = 6


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clause_spans(text: str) -> list[tuple[int, int]]:
    spans, last = [], 0
    for m in SPLIT_RE.finditer(text):
        if m.start() > last:
            spans.append((last, m.start()))
        last = m.end()
    if last < len(text):
        spans.append((last, len(text)))
    spans = [(a, b) for a, b in spans if text[a:b].strip()]
    if not spans:
        return [(0, len(text))]
    # merge overflow clauses into the last bucket
    if len(spans) > MAX_CLAUSES:
        head = spans[:MAX_CLAUSES - 1]
        tail = (spans[MAX_CLAUSES - 1][0], spans[-1][1])
        spans = head + [tail]
    return spans


class TBCData(Dataset):
    def __init__(self, rows, tok, extra: np.ndarray | None, max_clause=64, max_len=192, teacher=None):
        self.rows = rows
        self.tok = tok
        self.extra = extra
        self.teacher = teacher
        self.max_clause = max_clause
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text = self.rows[i]["text"]
        spans = clause_spans(text)
        iso = [self.tok(text[a:b], truncation=True, max_length=self.max_clause)["input_ids"] for a, b in spans]
        m = max(len(x) for x in iso)
        iso = [x + [0] * (m - len(x)) for x in iso]
        full = self.tok(text, truncation=True, max_length=self.max_len, return_offsets_mapping=True)
        ids = full["input_ids"]
        cid = []
        for s, e in full["offset_mapping"]:
            if s == e:
                cid.append(0)
                continue
            j = 0
            for k, (a, b) in enumerate(spans):
                if s < b and e > a:
                    j = k
                    break
            cid.append(j)
        item = {
            "iso_ids": torch.tensor(iso, dtype=torch.long),
            "ids": torch.tensor(ids, dtype=torch.long),
            "cid": torch.tensor(cid, dtype=torch.long),
            "label": int(self.rows[i]["label"]),
        }
        if self.extra is not None:
            item["extra"] = torch.tensor(self.extra[i], dtype=torch.float32)
        if self.teacher is not None:
            item["teacher"] = torch.tensor(float(self.teacher[i]))
        return item


def collate(batch):
    B = len(batch)
    M = max(x["iso_ids"].size(0) for x in batch)
    Lc = max(x["iso_ids"].size(1) for x in batch)
    iso = torch.zeros(B, M, Lc, dtype=torch.long)
    iso_mask = torch.zeros(B, M, Lc)
    L = max(x["ids"].size(0) for x in batch)
    ids = torch.zeros(B, L, dtype=torch.long)
    attn = torch.zeros(B, L)
    cid = torch.zeros(B, L, dtype=torch.long)
    for i, x in enumerate(batch):
        m, l = x["iso_ids"].shape
        iso[i, :m, :l] = x["iso_ids"]
        iso_mask[i, :m, :l] = 1
        l2 = x["ids"].size(0)
        ids[i, :l2] = x["ids"]
        attn[i, :l2] = 1
        cid[i, :l2] = x["cid"]
    out = {"iso_ids": iso, "iso_mask": iso_mask, "ids": ids, "attn": attn, "cid": cid,
           "cmask": iso_mask[:, :, 0].bool(), "label": torch.tensor([x["label"] for x in batch])}
    if "extra" in batch[0]:
        out["extra"] = torch.stack([x["extra"] for x in batch])
    if "teacher" in batch[0]:
        out["teacher"] = torch.stack([x["teacher"] for x in batch])
    return out


class TBC(nn.Module):
    def __init__(self, backbone, mode: str, k: int, hidden: int = 512, extra: int = 0, sigmoid: int = 1,
                 k_sent: int = 0):
        super().__init__()
        d = backbone.config.hidden_size
        self.backbone = backbone
        self.mode = mode
        self.sigmoid = bool(sigmoid)
        self.pool = "mean"
        self.k_sent = k_sent
        n_out = (k - k_sent) // 6 if mode == "partition" else (k - k_sent)
        self.bank = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, n_out))
        self.bank_sent = nn.Linear(d, k_sent) if k_sent else None
        self.scorer = nn.Linear(d, 1)
        self.drop_c = nn.Dropout(0.0)
        self.head = nn.Linear(k + extra, 2)

    def forward(self, b):
        if self.mode == "partition":
            # concept group j reads exactly clause j: the support is the clause
            B, M, L = b["iso_ids"].shape
            ids = b["iso_ids"].view(B * M, L)
            m = b["iso_mask"].view(B * M, L)
            h = self.backbone(input_ids=ids, attention_mask=m).last_hidden_state
            if self.pool == "cls":
                e = h[:, 0]
            else:
                e = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
            e = e.view(B, M, -1)
            v = self.bank(e)                       # (B, M, Kc)
            v = v * b["cmask"].unsqueeze(-1)       # missing clauses contribute 0
            full = torch.zeros(B, 6, v.size(-1), device=v.device, dtype=v.dtype)
            full[:, :v.size(1)] = v
            c = full.reshape(B, -1)                # (B, 6*Kc)
            if self.k_sent:
                hf = self.backbone(input_ids=b["ids"], attention_mask=b["attn"]).last_hidden_state[:, 0]
                c = torch.cat([self.bank_sent(hf), c], dim=1)
        elif self.mode in ("isolate", "hier"):
            B, M, L = b["iso_ids"].shape
            ids = b["iso_ids"].view(B * M, L)
            m = b["iso_mask"].view(B * M, L)
            h = self.backbone(input_ids=ids, attention_mask=m).last_hidden_state
            if self.pool == "cls":
                e = h[:, 0]
            else:
                e = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
            e = e.view(B, M, -1)
            c = self.bank(e).masked_fill(~b["cmask"].unsqueeze(-1), -1e9).max(1).values
            if self.k_sent:
                hf = self.backbone(input_ids=b["ids"], attention_mask=b["attn"]).last_hidden_state[:, 0]
                c = torch.cat([self.bank_sent(hf), c], dim=1)
        elif self.mode == "contextual":
            h = self.backbone(input_ids=b["ids"], attention_mask=b["attn"]).last_hidden_state
            M = b["cmask"].size(1)
            cid = b["cid"]
            onehot = torch.zeros(h.size(0), h.size(1), M, device=h.device)
            onehot.scatter_(2, cid.unsqueeze(-1), 1.0)
            onehot = onehot * b["attn"].unsqueeze(-1)
            e = torch.einsum("blm,bld->bmd", onehot, h) / onehot.sum(1).unsqueeze(-1).clamp_min(1)
            c = self.bank(e).masked_fill(~b["cmask"].unsqueeze(-1), -1e9).max(1).values
        elif self.mode == "global":
            h = self.backbone(input_ids=b["ids"], attention_mask=b["attn"]).last_hidden_state
            s = self.scorer(h).squeeze(-1).masked_fill(b["attn"] == 0, -1e4)
            a = torch.softmax(s, -1)
            e = (a.unsqueeze(-1) * h).sum(1)
            c = self.bank(e)
        else:
            raise ValueError(self.mode)
        if self.sigmoid:
            c = torch.sigmoid(c)
        c = self.drop_c(c)
        if "extra" in b:
            c = torch.cat([c, b["extra"]], dim=1)
        return self.head(c), c


def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            logits, _ = model(b)
            ps.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
            ys.append(b["label"].cpu().numpy())
    p, y = np.concatenate(ps), np.concatenate(ys)
    return {"macro_f1": float(f1_score(y, (p >= threshold).astype(int), average="macro")),
            "auc": float(roc_auc_score(y, p)),
            "acc": float(((p >= threshold) == y).mean())}, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["isolate", "contextual", "global", "hier", "partition"], default="isolate")
    ap.add_argument("--backbone", default=r"D:\models\chinese-roberta-wwm-ext")
    ap.add_argument("--extra", default="none", choices=["llm132", "none"])
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--k_sent", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--sigmoid", type=int, default=1)
    ap.add_argument("--pool", default="mean", choices=["mean", "cls"])
    ap.add_argument("--drop_c", type=float, default=0.0)
    ap.add_argument("--n_named", type=int, default=0)
    ap.add_argument("--concept_w", type=float, default=0.5)
    ap.add_argument("--l1_head", type=float, default=0.0)
    ap.add_argument("--distill_w", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_dir", default="results/tbc")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.backbone)
    backbone = AutoModel.from_pretrained(args.backbone)

    splits = {s: read_jsonl(ROOT / "data" / "llm_classification" / f"{s}.jsonl") for s in ("train", "val", "test")}
    extra = None
    if args.extra == "llm132":
        z = np.load(ROOT / "data" / "glm132.npz")
        extra = {s: z[f"{s}_x"] for s in ("train", "val", "test")}
        n_extra = extra["train"].shape[1]
    else:
        n_extra = 0

    teacher = None
    tp = ROOT / "data" / "teacher_probs.npz"
    if args.distill_w > 0 and tp.exists():
        z = np.load(tp)
        teacher = {s: z[s] for s in ("train", "val", "test")}
    ds = {s: TBCData(splits[s], tok, None if extra is None else extra[s], max_len=args.max_len,
                     teacher=None if teacher is None else teacher[s]) for s in splits}
    dl = {s: DataLoader(ds[s], batch_size=args.bs, shuffle=(s == "train"), collate_fn=collate, num_workers=0)
          for s in splits}

    model = TBC(backbone, args.mode, args.K, args.hidden, n_extra, args.sigmoid, args.k_sent).to(device)
    model.pool = args.pool
    model.drop_c.p = args.drop_c
    head_params = list(model.bank.parameters()) + list(model.scorer.parameters()) + list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=0.01)

    tag = args.tag or f"{args.mode}_{args.extra}_K{args.K}_s{args.seed}"
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    best = (-1, 0, None)
    hist = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for b in tqdm(dl["train"], desc=f"{tag} ep{epoch}", leave=False, mininterval=2.0, disable=None):
            b = {k: v.to(device) for k, v in b.items()}
            logits, c = model(b)
            loss = nn.functional.cross_entropy(logits, b["label"])
            if args.n_named and "extra" in b:
                tgt = b["extra"][:, :args.n_named].clamp(0.0, 1.0)
                loss = loss + args.concept_w * nn.functional.binary_cross_entropy(
                    c[:, :args.n_named].clamp(1e-6, 1 - 1e-6), tgt)
            if args.l1_head:
                loss = loss + args.l1_head * model.head.weight.abs().mean()
            if args.distill_w > 0 and "teacher" in b:
                loss = loss + args.distill_w * nn.functional.binary_cross_entropy_with_logits(
                    logits[:, 1], b["teacher"].clamp(1e-4, 1 - 1e-4))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item()
        val, _ = evaluate(model, dl["val"], device)
        hist.append({"epoch": epoch, "loss": run / len(dl["train"]), "val": val})
        print(f"{tag} epoch {epoch} loss {run / len(dl['train']):.4f} val F1 {val['macro_f1']:.4f} AUC {val['auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if val["macro_f1"] > best[0]:
            best = (val["macro_f1"], epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[2])
    test, pt = evaluate(model, dl["test"], device)
    val, pv = evaluate(model, dl["val"], device)
    out = {"config": vars(args), "tag": tag, "best_epoch": best[1], "val": val, "test": test, "history": hist}
    json.dump(out, open(out_dir / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    torch.save(best[2], out_dir / f"{tag}.pt")
    print(f"{tag} BEST val {val['macro_f1']:.4f} test {test['macro_f1']:.4f} AUC {test['auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()







