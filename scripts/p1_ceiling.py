"""P1: concept-ceiling probe for TOXICN.

Question this answers before any method work: if every concept were predicted
perfectly, how much Macro-F1 is available?  We compare

  * 132 LLM-scored adjective concepts (the existing named concept bank),
  * sparse-autoencoder features of a frozen Chinese RoBERTa (discovered, unnamed),
  * their union,
  * a [CLS] linear probe (black-box-ish reference).

Nothing here trains on the test split; test is only scored for reference and is
not used for any decision.

Usage (from the workspace root, conda env toxicnew):
    python scripts/p1_ceiling.py --out results/p1/ceiling.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "llm_classification"
FSCBM = Path(r"D:\fscbm")
GLM_TRAIN = FSCBM / "data" / "processed" / "TOXICN" / "glm-4-9b-chat" / "concept_train_glm-4-9b-chat_v2_3level.json"
GLM_TEST = FSCBM / "data" / "processed" / "TOXICN" / "glm-4-9b-chat" / "concept_test_glm-4-9b-chat_v2_3level.json"
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")

LAYER = 10
MAX_LEN = 160


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_glm(path: Path) -> dict[str, list[float]]:
    records = json.load(open(path, encoding="utf-8"))
    out: dict[str, list[float]] = {}
    for rec in records:
        content = rec.get("content", "")
        if content and content not in out:
            out[content] = rec.get("concept", [])
    return out


def encode_tokens(model, tok, texts: list[str], device: str) -> list[torch.Tensor]:
    feats: list[torch.Tensor] = []
    model.eval()
    for i in tqdm(range(0, len(texts), 32), desc="encode", leave=False, mininterval=1.0):
        batch = texts[i:i + 32]
        enc = tok(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True).hidden_states[LAYER]
        mask = enc["attention_mask"].bool()
        for b in range(out.size(0)):
            feats.append(out[b][mask[b]].half().cpu())
    return feats


class SAE(nn.Module):
    def __init__(self, d_in: int, d_hid: int):
        super().__init__()
        self.enc = nn.Linear(d_in, d_hid)
        self.dec = nn.Linear(d_hid, d_in)

    def forward(self, x):
        h = torch.relu(self.enc(x))
        return self.dec(h), h


def train_sae(tokens: list[torch.Tensor], d_hid: int, l1: float, steps: int, batch: int, device: str, seed: int = 0):
    torch.manual_seed(seed)
    flat = torch.cat(tokens, dim=0).float()
    d_in = flat.size(1)
    sae = SAE(d_in, d_hid).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    n = flat.size(0)
    for step in tqdm(range(steps), desc="sae", leave=False, mininterval=2.0):
        idx = torch.randint(0, n, (batch,))
        x = flat[idx].to(device)
        xhat, h = sae(x)
        loss = ((xhat - x) ** 2).mean() + l1 * h.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            tqdm.write(f"  step {step} loss {loss.item():.4f} l0 {(h > 1e-6).float().sum(1).mean().item():.1f}")
    return sae


def sae_features(sae, tokens: list[torch.Tensor], device: str) -> np.ndarray:
    sae.eval()
    out = np.zeros((len(tokens), sae.enc.out_features), dtype=np.float32)
    with torch.no_grad():
        for i, seq in enumerate(tqdm(tokens, desc="sae-feat", leave=False, mininterval=2.0)):
            h = torch.relu(sae.enc(seq.float().to(device)))
            out[i] = h.max(dim=0).values.cpu().numpy()
    return out


def evaluate(name: str, xtr, ytr, xva, yva, xte, yte) -> dict:
    scaler = StandardScaler().fit(xtr)
    xtr, xva, xte = scaler.transform(xtr), scaler.transform(xva), scaler.transform(xte)
    clf = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
    clf.fit(xtr, ytr)
    out = {"name": name, "dim": int(xtr.shape[1])}
    for split, x, y in (("val", xva, yva), ("test", xte, yte)):
        p = clf.predict_proba(x)[:, 1]
        out[split] = {
            "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
            "auc": float(roc_auc_score(y, p)),
            "acc": float(((p >= 0.5) == y).mean()),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/p1/ceiling.json")
    ap.add_argument("--d_hid", type=int, default=6144)
    ap.add_argument("--l1", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in ("train", "val", "test")}
    texts = {s: [r["text"] for r in rows] for s, rows in splits.items()}
    labels = {s: np.array([int(r["label"]) for r in rows]) for s, rows in splits.items()}
    print({s: len(v) for s, v in texts.items()})

    glm = {**load_glm(GLM_TRAIN), **load_glm(GLM_TEST)}
    hit = {s: sum(1 for t in texts[s] if t in glm) for s in texts}
    print("glm coverage", hit)
    n_concept = len(next(iter(glm.values())))
    x_llm = {s: np.array([glm.get(t, [0.0] * n_concept) for t in texts[s]], dtype=np.float32) for s in texts}

    device = args.device if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(PLM))
    model = AutoModel.from_pretrained(str(PLM)).to(device)

    cache = ROOT / "results" / "p1" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    toks = {}
    for s in ("train", "val", "test"):
        path = cache / f"tokens_{s}.pt"
        if path.exists():
            toks[s] = torch.load(path)
        else:
            toks[s] = encode_tokens(model, tok, texts[s], device)
            torch.save(toks[s], path)
        print(s, "tokens", sum(t.size(0) for t in toks[s]))

    sae_path = cache / f"sae_{args.d_hid}_{args.l1}.pt"
    if sae_path.exists():
        sae = SAE(model.config.hidden_size, args.d_hid).to(device)
        sae.load_state_dict(torch.load(sae_path))
    else:
        sae = train_sae(toks["train"], args.d_hid, args.l1, args.steps, 4096, device, args.seed)
        torch.save(sae.state_dict(), sae_path)

    x_sae = {s: sae_features(sae, toks[s], device) for s in toks}
    x_cls = {s: np.concatenate([t.float().mean(0).numpy()[None] for t in toks[s]], axis=0) for s in toks}

    results = []
    results.append(evaluate("llm132", x_llm["train"], labels["train"], x_llm["val"], labels["val"], x_llm["test"], labels["test"]))
    results.append(evaluate("sae", x_sae["train"], labels["train"], x_sae["val"], labels["val"], x_sae["test"], labels["test"]))
    results.append(evaluate("llm+sae", np.hstack([x_llm["train"], x_sae["train"]]), labels["train"],
                            np.hstack([x_llm["val"], x_sae["val"]]), labels["val"],
                            np.hstack([x_llm["test"], x_sae["test"]]), labels["test"]))
    results.append(evaluate("meanpool768", x_cls["train"], labels["train"], x_cls["val"], labels["val"], x_cls["test"], labels["test"]))

    for r in results:
        print(f"{r['name']:>12s} dim={r['dim']:5d}  val F1 {r['val']['macro_f1']:.4f}  val AUC {r['val']['auc']:.4f}  test F1 {r['test']['macro_f1']:.4f}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"config": vars(args), "results": results}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
