"""P2: are clause-level (bound) concepts enough for TOXICN?

Builds a concept layer that only ever reads a clause in isolation, clusters
clause representations into K prototypes, and probes the label from the
prototype activations.  The contextualised variant pools clause positions from a
full-text encoding, which is what current text CBMs effectively do.

Usage:
    python scripts/p2_clause_concepts.py --K 256 --out results/p2/clause.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "llm_classification"
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")
SPLIT_RE = re.compile(r"[，。！？；、,.!?;\n\r]+")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in SPLIT_RE.split(text)]
    parts = [p for p in parts if len(p) >= 2]
    return parts or [text]


@torch.no_grad()
def encode_texts(model, tok, texts, device, max_len=160, bs=64, layer=10):
    out = []
    model.eval()
    for i in tqdm(range(0, len(texts), bs), desc="encode", leave=False, mininterval=2.0):
        batch = texts[i:i + bs]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        h = model(**enc, output_hidden_states=True).hidden_states[layer]
        mask = enc["attention_mask"].bool()
        for b in range(h.size(0)):
            out.append(h[b][mask[b]].float().cpu())
    return out


def pool_prototypes(embs: list[torch.Tensor], km: MiniBatchKMeans, tau: float) -> np.ndarray:
    centers = torch.tensor(km.cluster_centers_, dtype=torch.float32)
    centers = torch.nn.functional.normalize(centers, dim=1)
    feats = np.zeros((len(embs), centers.size(0)), dtype=np.float32)
    for i, e in enumerate(embs):
        z = torch.nn.functional.normalize(e, dim=1)
        sim = z @ centers.t()
        feats[i] = torch.softmax(sim / tau, dim=1).sum(0).numpy()
    return feats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--out", default="results/p2/clause.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(PLM))
    model = AutoModel.from_pretrained(str(PLM)).to(device)

    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in ("train", "val", "test")}
    labels = {s: np.array([int(r["label"]) for r in rows]) for s, rows in splits.items()}

    # 1) isolated clause encoding (bound)
    clauses = {s: [split_clauses(r["text"]) for r in rows] for s, rows in splits.items()}
    flat = {s: [c for cs in clauses[s] for c in cs] for s in clauses}
    print({s: len(v) for s, v in flat.items()})
    clause_emb = {s: encode_texts(model, tok, flat[s], device, max_len=64) for s in flat}

    # 2) full-text encoding, clause positions pooled (contextualised)
    text_emb = {s: encode_texts(model, tok, [r["text"] for r in splits[s]], device) for s in splits}

    feats_bound, feats_ctx = {}, {}
    km = MiniBatchKMeans(n_clusters=args.K, random_state=0, batch_size=2048, n_init=5).fit(
        np.concatenate([e.numpy() for e in clause_emb["train"]], axis=0)
    )
    for s in splits:
        feats_bound[s] = pool_prototypes(clause_emb[s], km, args.tau)
        # contextualised: mean of full-text token states over the clause's char span
        rows, toks = splits[s], text_emb[s]
        feats_ctx[s] = np.zeros((len(rows), args.K), dtype=np.float32)
        for i, (r, h) in enumerate(zip(rows, toks)):
            # crude alignment: use punctuation segments of the encoded text
            text = r["text"]
            cuts = [(m.start(), m.end()) for m in SPLIT_RE.finditer(text)]
            segs, last = [], 0
            for a, b in cuts:
                if a > last:
                    segs.append(text[last:a])
                last = b
            if last < len(text):
                segs.append(text[last:])
            segs = [x for x in segs if len(x) >= 2] or [text]
            # token states -> split by relative length into segments
            n = h.size(0)
            total = sum(len(x) for x in segs)
            idx, start = [], 0
            for x in segs:
                ln = max(1, round(n * len(x) / total))
                idx.append((start, min(n, start + ln)))
                start += ln
            cents = torch.nn.functional.normalize(
                torch.tensor(km.cluster_centers_, dtype=torch.float32), dim=1)
            acc = torch.zeros(args.K)
            for a, b in idx:
                if b <= a:
                    continue
                z = torch.nn.functional.normalize(h[a:b].mean(0, keepdim=True), dim=1)
                acc += torch.softmax((z @ cents.t()).squeeze(0) / args.tau, 0)
            feats_ctx[s][i] = acc.numpy()

    results = {}
    for name, feats in (("bound_clause", feats_bound), ("contextual_clause", feats_ctx)):
        scaler = StandardScaler().fit(feats["train"])
        clf = LogisticRegression(max_iter=800, C=1.0).fit(scaler.transform(feats["train"]), labels["train"])
        res = {"dim": int(feats["train"].shape[1])}
        for s in ("val", "test"):
            p = clf.predict_proba(scaler.transform(feats[s]))[:, 1]
            res[s] = {"macro_f1": float(f1_score(labels[s], (p >= 0.5).astype(int), average="macro")),
                      "auc": float(roc_auc_score(labels[s], p))}
        results[name] = res
        print(name, res)

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"config": vars(args), "results": results}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
