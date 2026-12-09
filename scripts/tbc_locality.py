"""Support certificates: how local is a trained TBC under a clause edit?

We swap a clause with a *donor clause taken from another sample of the same
split*, so the edit stays in distribution.  A model whose concepts are bound to
clauses must move only the concepts bound to the edited clause; a model that
reads the whole text moves most of them.

Usage:
    python scripts/tbc_locality.py --ckpt results/tbc/iso_d_none.pt results/tbc/ctx_d_none.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tbc_train import TBC, TBCData, clause_spans, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def build(cfg, backbone, ckpt):
    from transformers import AutoModel

    bb = AutoModel.from_pretrained(backbone)
    n_extra = 132 if cfg["extra"] == "llm132" else 0
    m = TBC(bb, cfg["mode"], cfg["K"], cfg["hidden"], n_extra, cfg["sigmoid"], cfg["k_sent"])
    m.pool = cfg.get("pool", "mean")
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.cuda().eval()


@torch.no_grad()
def run(model, ds, bs=32):
    from torch.utils.data import DataLoader

    from tbc_train import collate

    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    cs, ps, reg = [], [], []
    for b in dl:
        b = {k: v.to("cuda") for k, v in b.items()}
        logits, c = model(b)
        cs.append(c.cpu().numpy())
        ps.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
        if model.mode in ("isolate", "hier") and model.k_sent < model.head.in_features:
            B, M, L = b["iso_ids"].shape
            ids = b["iso_ids"].view(B * M, L)
            mk = b["iso_mask"].view(B * M, L)
            h = model.backbone(input_ids=ids, attention_mask=mk).last_hidden_state
            if model.pool == "cls":
                e = h[:, 0]
            else:
                e = (h * mk.unsqueeze(-1)).sum(1) / mk.sum(1, keepdim=True).clamp_min(1)
            e = e.view(B, M, -1)
            v = model.bank(e).masked_fill(~b["cmask"].unsqueeze(-1), -1e9)
            reg.append(v.argmax(1).cpu().numpy())
    return (np.concatenate(cs), np.concatenate(ps),
            np.concatenate(reg) if reg else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--backbone", default="/root/autodl-tmp/models/chinese-roberta-wwm-ext")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results/tbc/locality.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    rows_all = read_jsonl(ROOT / "data" / "llm_classification" / "val.jsonl")[:args.n]
    donors = []
    for r in rows_all:
        sp = clause_spans(r["text"])
        donors.append(r["text"][sp[0][0]:sp[0][1]])
    # shift by one so no sample donates to itself
    donors = donors[1:] + donors[:1]

    z = np.load(ROOT / "data" / "glm132.npz")
    extra_all = z["val_x"][:args.n]
    res = {}
    for ck in args.ckpt:
        cfg = json.load(open(ck.replace(".pt", ".json"), encoding="utf-8"))["config"]
        model = build(cfg, args.backbone, ck)
        tok = AutoTokenizer.from_pretrained(args.backbone)
        ex = extra_all if cfg["extra"] == "llm132" else None
        base = TBCData(rows_all, tok, ex, max_len=cfg["max_len"])
        c0, p0, reg0 = run(model, base)

        edited, kept = [], []
        for r, d in zip(rows_all, donors):
            sp = clause_spans(r["text"])
            a, b = sp[0]
            edited.append({"text": r["text"][:a] + d + r["text"][b:], "label": r["label"]})
            parts = [r["text"][x:y] if i == 0 else d for i, (x, y) in enumerate(sp)]
            kept.append({"text": "，".join(parts), "label": r["label"]})

        m = {}
        for name, rr in (("edit_clause0", edited), ("keep_clause0", kept)):
            ds = TBCData(rr, tok, ex, max_len=cfg["max_len"])
            c, p, _ = run(model, ds)
            dc = np.abs(c - c0)[:, :cfg["K"]]
            m[name] = {
                "dp": float(np.abs(p - p0).mean()),
                "flip": float(((p >= 0.5) != (p0 >= 0.5)).mean()),
                "moved_all": float((dc > 0.05).mean()),
                "mean_dc": float(dc.mean()),
            }
            if name == "edit_clause0" and model.mode == "partition":
                ks = model.k_sent
                kc = model.bank[-1].out_features
                dc_clause = dc[:, ks:]
                moved = dc_clause > 0.05
                m[name]["moved_bound"] = float(moved[:, :kc].mean())
                m[name]["moved_unbound"] = float(moved[:, kc:].mean())
            elif reg0 is not None and name == "edit_clause0":
                ks = model.k_sent
                dc_clause = dc[:, ks:]
                unbound = reg0 != 0
                m[name]["moved_unbound"] = float((dc_clause[unbound] > 0.05).mean()) if unbound.any() else None
                m[name]["moved_bound"] = float((dc_clause[~unbound] > 0.05).mean()) if (~unbound).any() else None
        res[Path(ck).stem] = {"config": {k: cfg[k] for k in ("mode", "K", "k_sent", "extra")}, **m}
        print(Path(ck).stem, json.dumps(m, indent=0)[:500], flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
