"""P3: how much does hard support-binding cost?

Compares concept layers on top of a frozen Chinese RoBERTa:

  isolate     concepts read one clause at a time; the clause is encoded in
              isolation (exact support, certifiable binding)
  contextual  same clause-level readout, but the clause vector is pooled from
              the full-text encoding (what text CBMs effectively do)
  +llm132     the same layer with the 132 named adjective concepts appended as
              sentence-level concepts

Only label cross-entropy is used; no concept supervision.

Usage:
    python scripts/p3_bound_cbm.py --K 256 --out results/p3/bound.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "llm_classification"
FSCBM = Path(r"D:\fscbm")
GLM_TRAIN = FSCBM / "data" / "processed" / "TOXICN" / "glm-4-9b-chat" / "concept_train_glm-4-9b-chat_v2_3level.json"
GLM_TEST = FSCBM / "data" / "processed" / "TOXICN" / "glm-4-9b-chat" / "concept_test_glm-4-9b-chat_v2_3level.json"
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")
SPLIT_RE = re.compile(r"[，。！？；、,.!?;\n\r]+")
LAYER = 10


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_glm(path: Path) -> dict[str, list[float]]:
    out = {}
    for rec in json.load(open(path, encoding="utf-8")):
        c = rec.get("content", "")
        if c and c not in out:
            out[c] = rec.get("concept", [])
    return out


def clause_char_spans(text: str) -> list[tuple[int, int]]:
    spans, last = [], 0
    for m in SPLIT_RE.finditer(text):
        if m.start() > last:
            spans.append((last, m.start()))
        last = m.end()
    if last < len(text):
        spans.append((last, len(text)))
    spans = [(a, b) for a, b in spans if len(text[a:b].strip()) >= 2]
    return spans or [(0, len(text))]


@torch.no_grad()
def encode(model, tok, texts, device, max_len=160, bs=64, offsets=False, layer=LAYER):
    states, offs = [], []
    model.eval()
    for i in tqdm(range(0, len(texts), bs), desc="encode", leave=False, mininterval=2.0):
        batch = texts[i:i + bs]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt",
                  return_offsets_mapping=offsets)
        om = enc.pop("offset_mapping") if offsets else None
        enc = {k: v.to(device) for k, v in enc.items()}
        h = model(**enc, output_hidden_states=True).hidden_states[layer]
        mask = enc["attention_mask"].bool()
        for b in range(h.size(0)):
            states.append(h[b][mask[b]].float().cpu())
            if offsets:
                offs.append(om[b][mask[b].cpu()].numpy())
    return (states, offs) if offsets else states


class ConceptBank(nn.Module):
    def __init__(self, d_in: int, n_concept: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, n_concept))

    def forward(self, x):  # (B, R, d) -> (B, K), max over regions
        return self.net(x).max(dim=1).values


def pad(batch_list, device="cuda"):
    m = max(x.size(0) for x in batch_list)
    out = torch.zeros(len(batch_list), m, batch_list[0].size(1))
    for i, x in enumerate(batch_list):
        out[i, :x.size(0)] = x
    return out.to(device)


def train_eval(name, x_tr, extra_tr, y_tr, x_va, extra_va, y_va, x_te, extra_te, y_te,
               k, epochs=30, lr=1e-3, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    d_in = x_tr.size(-1)
    extra_dim = extra_tr.size(1) if extra_tr is not None else 0
    bank = ConceptBank(d_in, k).cuda()
    head = nn.Linear(k + extra_dim, 2).cuda()
    opt = torch.optim.AdamW(list(bank.parameters()) + list(head.parameters()), lr=lr, weight_decay=wd)
    yt = torch.tensor(y_tr, dtype=torch.long, device="cuda")
    best = (-1.0, 0, None, None)
    for ep in range(epochs):
        bank.train(); head.train()
        perm = torch.randperm(x_tr.size(0))
        for i in range(0, x_tr.size(0), 128):
            idx = perm[i:i + 128]
            c = bank(x_tr[idx].cuda())
            if extra_dim:
                c = torch.cat([c, extra_tr[idx].cuda()], dim=1)
            loss = nn.functional.cross_entropy(head(c), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        bank.eval(); head.eval()
        with torch.no_grad():
            c = bank(x_va.cuda())
            if extra_dim:
                c = torch.cat([c, extra_va.cuda()], dim=1)
            pv = torch.softmax(head(c).float(), -1)[:, 1].cpu().numpy()
        f1 = f1_score(y_va, (pv >= 0.5).astype(int), average="macro")
        if f1 > best[0]:
            best = (f1, ep, {k2: v.detach().clone() for k2, v in bank.state_dict().items()},
                    {k2: v.detach().clone() for k2, v in head.state_dict().items()})
    bank.load_state_dict(best[2]); head.load_state_dict(best[3])
    bank.eval(); head.eval()
    with torch.no_grad():
        c = bank(x_va.cuda())
        if extra_dim:
            c = torch.cat([c, extra_va.cuda()], dim=1)
        pv = torch.softmax(head(c).float(), -1)[:, 1].cpu().numpy()
        c = bank(x_te.cuda())
        if extra_dim:
            c = torch.cat([c, extra_te.cuda()], dim=1)
        pt = torch.softmax(head(c).float(), -1)[:, 1].cpu().numpy()
    return {
        "name": name, "k": k, "best_epoch": best[1],
        "val": {"macro_f1": float(f1_score(y_va, (pv >= 0.5).astype(int), average="macro")),
                "auc": float(roc_auc_score(y_va, pv))},
        "test": {"macro_f1": float(f1_score(y_te, (pt >= 0.5).astype(int), average="macro")),
                 "auc": float(roc_auc_score(y_te, pt))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="results/p3/bound.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(PLM))
    model = AutoModel.from_pretrained(str(PLM)).to(device)
    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in ("train", "val", "test")}
    labels = {s: np.array([int(r["label"]) for r in rows]) for s, rows in splits.items()}
    texts = {s: [r["text"] for r in rows] for s, rows in splits.items()}

    full, offs = {}, {}
    for s in splits:
        full[s], offs[s] = encode(model, tok, texts[s], device, offsets=True)

    ctx, clauses = {}, {}
    for s in splits:
        reps_ctx = []
        cs_all = []
        for h, om, text in zip(full[s], offs[s], texts[s]):
            cs = clause_char_spans(text)
            cs_all.append(cs)
            rows = []
            for a, b in cs:
                sel = (om[:, 0] < b) & (om[:, 1] > a)
                rows.append(h[sel].mean(0) if sel.any() else h.mean(0))
            reps_ctx.append(torch.stack(rows))
        ctx[s] = reps_ctx
        clauses[s] = cs_all

    flat = {s: [texts[s][i][a:b] for i, cs in enumerate(clauses[s]) for a, b in cs] for s in splits}
    flat_emb = {s: encode(model, tok, flat[s], device, max_len=64) for s in splits}
    iso = {}
    for s in splits:
        out, p = [], 0
        for cs in clauses[s]:
            out.append(torch.stack([e.mean(0) for e in flat_emb[s][p:p + len(cs)]]))
            p += len(cs)
        iso[s] = out

    glm = {**load_glm(GLM_TRAIN), **load_glm(GLM_TEST)}
    n_c = len(next(iter(glm.values())))
    glm_feat = {s: torch.tensor([glm.get(t, [0.0] * n_c) for t in texts[s]], dtype=torch.float32) for s in splits}
    print("glm dim", n_c, "coverage", {s: sum(t in glm for t in texts[s]) for s in texts})

    xs = {name: {s: pad(src[s]) for s in splits} for name, src in (("isolate", iso), ("contextual", ctx))}
    y = labels

    results = []
    for name in ("isolate", "contextual"):
        r = train_eval(name, xs[name]["train"], None, y["train"], xs[name]["val"], None, y["val"],
                       xs[name]["test"], None, y["test"], args.K, epochs=args.epochs)
        results.append(r); print(r)
        r2 = train_eval(name + "+llm132", xs[name]["train"], glm_feat["train"], y["train"],
                        xs[name]["val"], glm_feat["val"], y["val"],
                        xs[name]["test"], glm_feat["test"], y["test"], args.K, epochs=args.epochs)
        results.append(r2); print(r2)

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"config": vars(args), "results": results}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
