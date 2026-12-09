"""Concept drift under meaning-preserving form changes (ToxiCloakCN).

Same sentence, homophone/emoji-cloaked keywords, identical label.  A concept
that is a function of *meaning* must not move; a concept that is a function of
*form* will.

Usage:
    python scripts/tbc_drift.py --ckpt results/tbc/ctx_d_none.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from tbc_train import TBC, TBCData, collate, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def load_model(cfg, backbone, ckpt):
    from transformers import AutoModel

    bb = AutoModel.from_pretrained(backbone)
    n_extra = 132 if cfg["extra"] == "llm132" else 0
    m = TBC(bb, cfg["mode"], cfg["K"], cfg["hidden"], n_extra, cfg["sigmoid"], cfg["k_sent"])
    m.pool = cfg.get("pool", "mean")
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.cuda().eval()


@torch.no_grad()
def infer(m, ds, bs=32):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    cs, ps, ys = [], [], []
    for b in dl:
        b = {k: v.cuda() for k, v in b.items()}
        logits, c = m(b)
        cs.append(c.cpu().numpy())
        ps.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
        ys.append(b["label"].cpu().numpy())
    return np.concatenate(cs), np.concatenate(ps), np.concatenate(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--backbone", default="/root/autodl-tmp/models/chinese-roberta-wwm-ext")
    ap.add_argument("--data", default="data/toxicloak")
    ap.add_argument("--out", default="results/drift/toxicloak.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.backbone)
    data = {s: read_jsonl(ROOT / args.data / f"{s}.jsonl") for s in ("base", "homo", "emoji")}
    res = {}
    for ck in args.ckpt:
        cfg = json.load(open(ck.replace(".pt", ".json"), encoding="utf-8"))["config"]
        m = load_model(cfg, args.backbone, ck)
        out = {}
        base_c = base_p = None
        for s in ("base", "homo", "emoji"):
            ds = TBCData(data[s], tok, None, max_len=cfg["max_len"])
            c, p, y = infer(m, ds)
            out[s] = {"macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
                      "acc": float(((p >= 0.5) == y).mean())}
            if s == "base":
                base_c, base_p = c, p
            else:
                dc = np.abs(c - base_c)
                dp = np.abs(p - base_p)
                out[s].update({
                    "flip": float(((p >= 0.5) != (base_p >= 0.5)).mean()),
                    "dp": float(dp.mean()),
                    "dc_mean": float(dc.mean()),
                    "moved_gt_005": float((dc > 0.05).mean()),
                    "moved_gt_020": float((dc > 0.20).mean()),
                })
        res[Path(ck).stem] = out
        print(Path(ck).stem, json.dumps(out, indent=1)[:600], flush=True)
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
