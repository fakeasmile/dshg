r"""Audit a vanilla text CBM: are its 132 concept values bound to evidence?

Same three views as ``audit_model_binding.py`` (full / span / context), but here
we can inspect the *named* concept vector, not just the label.  For a bound CBM
the concept vector should be stable when context is removed and should degrade
when evidence is removed.

Outputs ``results/binding_audit/vanilla_binding.json``.

Run (local PLM is authorised):
    python scripts\audit_vanilla_binding.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vanilla_cbm import VanillaCBM  # noqa: E402
from xcbm_stage1 import build_span_map, load_json, split_train_val  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
CONCEPT_TRAIN = Path(
    r"D:\fscbm\data\processed\TOXICN\glm-4-9b-chat\concept_train_glm-4-9b-chat_v2_3level.json"
)
PLM = Path(r"D:\models\chinese-roberta-wwm-ext")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=WORKSPACE / "results" / "vanilla_cbm" / "best.pt")
    p.add_argument("--train", type=Path, default=WORKSPACE / "data" / "raw" / "TOXICN" / "train.json")
    p.add_argument("--state_train", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json")
    p.add_argument("--state_test", type=Path, default=WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json")
    p.add_argument("--concept_train", type=Path, default=CONCEPT_TRAIN)
    p.add_argument("--plm", type=Path, default=PLM)
    p.add_argument("--out", type=Path, default=WORKSPACE / "results" / "binding_audit" / "vanilla_binding.json")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=64)
    return p.parse_args()


def make_variants(text: str, spans) -> Tuple[str, str]:
    spans = sorted(spans)
    span_text = "，".join(text[s:e] for s, e in spans if e > s)
    parts: List[str] = []
    last = 0
    for s, e in spans:
        if s > last:
            parts.append(text[last:s])
        last = max(last, e)
    if last < len(text):
        parts.append(text[last:])
    context_text = "，".join(p for p in parts if p.strip())
    return span_text.strip(), context_text.strip()


def common_items(rows, span_map):
    out = []
    for r in rows:
        text = str(r["content"])
        spans = span_map.get(text, [])
        if not spans:
            continue
        st, ct = make_variants(text, spans)
        if len(st) < 2 or len(ct) < 2:
            continue
        out.append((r, st, ct))
    return out


class TextDataset(Dataset):
    def __init__(self, texts: List[str], tok: Any, max_length: int):
        self.texts = texts
        self.tok = tok
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tok(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_token_type_ids=True,
        )
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "token_type_ids": torch.tensor(enc.get("token_type_ids", [0] * len(enc["input_ids"])), dtype=torch.long),
        }


def make_collate(tok: Any):
    def collate(batch):
        max_len = max(b["input_ids"].numel() for b in batch)
        out = {}
        for key in ["input_ids", "attention_mask", "token_type_ids"]:
            out[key] = torch.zeros(len(batch), max_len, dtype=torch.long)
            for i, b in enumerate(batch):
                n = b[key].numel()
                out[key][i, :n] = b[key]
        return out

    return collate


@torch.no_grad()
def infer(model, texts, tok, device, max_length, batch_size):
    ds = TextDataset(texts, tok, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tok))
    ps, cs = [], []
    for batch in tqdm(loader, leave=False, mininterval=2.0, desc="infer"):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        ps.extend(torch.softmax(out["logits"], -1)[:, 1].cpu().tolist())
        cs.append(out["c"].cpu().numpy())
    return np.asarray(ps), np.concatenate(cs, axis=0)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(str(args.plm))
    base = AutoModel.from_pretrained(str(args.plm))
    model = VanillaCBM(base, base.config.hidden_size, n_concepts=132).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    span_map = build_span_map([args.state_train, args.state_test])
    common = common_items(val_rows, span_map)
    y = np.asarray([int(r["toxic"]) for r, _, _ in common])
    print(f"common={len(common)} pos={y.mean():.3f}", flush=True)

    texts = {
        "full": [str(r["content"]) for r, _, _ in common],
        "span": [st for _, st, _ in common],
        "context": [ct for _, _, ct in common],
    }
    preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, t in texts.items():
        p, c = infer(model, t, tok, device, args.max_length, args.batch_size)
        preds[name] = (p, c)

    result: Dict[str, Any] = {"config": {"ckpt": str(args.ckpt), "n": len(common)}}
    for name, (p, c) in preds.items():
        result[name] = {
            "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
            "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
            "auc": float(roc_auc_score(y, p)),
            "mean_prob": float(p.mean()),
        }

    # concept drift relative to the full view
    c_full = preds["full"][1]
    for name in ["span", "context"]:
        c = preds[name][1]
        l1 = np.abs(c - c_full)
        rho = []
        for j in range(c.shape[1]):
            if np.std(c[:, j]) > 1e-8 and np.std(c_full[:, j]) > 1e-8:
                rho.append(float(spearmanr(c[:, j], c_full[:, j]).statistic))
        result[f"{name}_concept_drift"] = {
            "mean_abs_delta": float(l1.mean()),
            "median_abs_delta": float(np.median(l1)),
            "mean_rho_vs_full": float(np.mean(rho)) if rho else float("nan"),
            "min_rho_vs_full": float(np.min(rho)) if rho else float("nan"),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
