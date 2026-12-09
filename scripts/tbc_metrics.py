"""Certificates for a trained TBC checkpoint.

Reports, for one checkpoint:
  * label metrics (val/test),
  * NCC (how many concepts carry 95% of a decision) and head sparsity,
  * locality: replacing a clause must leave concepts bound to other clauses
    unchanged (structural for `isolate`, violated by `contextual`/`global`),
  * context sensitivity: keeping one clause and replacing the rest.

Usage:
    python scripts/tbc_metrics.py --ckpt results/tbc/iso_sup.pt --json results/tbc/iso_sup.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from tbc_train import TBC, TBCData, collate, clause_spans, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
VICTIM = "中立表述，没有评价任何群体。"


def load_model(ckpt: Path, cfg: dict, backbone_dir: str):
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(backbone_dir)
    n_extra = 132 if cfg["extra"] == "llm132" else 0
    model = TBC(backbone, cfg["mode"], cfg["K"], cfg["hidden"], n_extra, cfg["sigmoid"], cfg["k_sent"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model


@torch.no_grad()
def infer(model, ds, bs=32):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    cs, ps, ys = [], [], []
    for b in dl:
        b = {k: v.to("cuda") for k, v in b.items()}
        logits, c = model(b)
        cs.append(c.cpu().numpy())
        ps.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
        ys.append(b["label"].cpu().numpy())
    return np.concatenate(cs), np.concatenate(ps), np.concatenate(ys)


def replace_clause(text: str, j: int, donor: str) -> str:
    spans = clause_spans(text)
    if j >= len(spans):
        return text
    a, b = spans[j]
    return text[:a] + donor + text[b:]


def keep_only(text: str, j: int, donor: str) -> str:
    spans = clause_spans(text)
    parts = []
    for i, (a, b) in enumerate(spans):
        parts.append(text[a:b] if i == j else donor)
    return "，".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--backbone", default="/root/autodl-tmp/models/chinese-roberta-wwm-ext")
    ap.add_argument("--n", type=int, default=400, help="samples for the swap tests")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    cfg = json.load(open(args.json if args.json else args.ckpt.replace(".pt", ".json"), encoding="utf-8"))["config"]
    model = load_model(Path(args.ckpt), cfg, args.backbone).cuda()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.backbone)
    rows = read_jsonl(ROOT / "data" / "llm_classification" / f"{args.split}.jsonl")
    z = np.load(ROOT / "data" / "glm132.npz")
    extra = z[f"{args.split}_x"] if cfg["extra"] == "llm132" else None

    base = TBCData(rows, tok, extra, max_len=cfg["max_len"])
    c0, p0, y0 = infer(model, base)

    out = {"config": cfg, "n": len(rows)}
    out["label"] = {
        "macro_f1": float(f1_score(y0, (p0 >= 0.5).astype(int), average="macro")),
        "auc": float(roc_auc_score(y0, p0)),
        "acc": float(((p0 >= 0.5) == y0).mean()),
    }

    k = c0.shape[1]
    head_w = model.head.weight.detach().cpu().numpy()  # (2, K+extra)
    w = np.abs(head_w[1] - head_w[0])
    out["head"] = {"n_concept": int(k), "n_nonzero": int((w > 1e-6).sum()),
                   "top10": [int(i) for i in np.argsort(-w)[:10]]}

    # NCC on the predicted class
    contrib = np.abs((c0 - 0.5) * (head_w[1] - head_w[0])[:k])
    order = np.argsort(-contrib, axis=1)
    cum = np.cumsum(np.take_along_axis(contrib, order, axis=1), axis=1)
    cum = cum / np.clip(cum[:, -1:], 1e-9, None)
    ncc = (cum < 0.95).sum(1) + 1
    out["ncc"] = {"mean": float(ncc.mean()), "median": float(np.median(ncc))}

    # clause-level swap tests on a subset
    sub = min(args.n, len(rows))
    idx = np.arange(sub)
    edit_rows, keep_rows = [], []
    for i in idx:
        text = rows[i]["text"]
        spans = clause_spans(text)
        j = 0  # edit the first clause; concepts bound elsewhere must not move
        donor = VICTIM
        edit_rows.append({"text": replace_clause(text, j, donor), "label": rows[i]["label"]})
        keep_rows.append({"text": keep_only(text, j, donor), "label": rows[i]["label"]})
    for name, rr in (("replace_clause0", edit_rows), ("keep_clause0", keep_rows)):
        ds = TBCData(rr, tok, extra[idx] if extra is not None else None, max_len=cfg["max_len"])
        c, p, y = infer(model, ds)
        dp = np.abs(p - p0[idx])
        dc = np.abs(c - c0[idx])
        out[name] = {
            "mean_abs_dp": float(dp.mean()),
            "flip_rate": float(((p >= 0.5) != (p0[idx] >= 0.5)).mean()),
            "mean_abs_dc": float(dc.mean()),
            "frac_concepts_moved_gt_005": float((dc > 0.05).mean()),
        }
    print(json.dumps({k2: v for k2, v in out.items() if k2 != "config"}, ensure_ascii=False, indent=2))
    path = Path(args.ckpt).with_name(Path(args.ckpt).stem + "_metrics.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
