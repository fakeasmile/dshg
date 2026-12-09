r"""Can CBM concepts predict when the LLM is wrong?

If yes, a concept-reliability gate is a real mechanism; if AUC ~0.5, the
concept interface has no arbitration signal and we should not claim it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcbm_stage1 import XDataset, XCBM, build_span_map, collate, load_json, split_train_val  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("results/xcbm_stage1_concept128_ema/K128_R64/best.pt"))
    p.add_argument("--llm_val", type=Path, default=Path("results/llm_classifier/val_predictions.jsonl"))
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--state_train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--state_test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out", type=Path, default=Path("results/fusion/concept_gate.json"))
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    cargs = ck["args"]
    tok = AutoTokenizer.from_pretrained(str(args.model_path))
    base = AutoModel.from_pretrained(str(args.model_path))
    model = XCBM(base, base.config.hidden_size, int(cargs["K"]), int(cargs["R"]), use_residual=False, topic_conditioned=bool(cargs.get("topic_conditioned", False)), topic_experts=bool(cargs.get("topic_experts", False)), uniform_subspaces=bool(cargs.get("uniform_subspaces", False)), n_subspaces=int(cargs.get("n_subspaces", 4)), n_heads=int(cargs.get("n_heads", 1))).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = load_json(args.train)
    _, val_rows = split_train_val(rows, args.val_ratio, args.seed)
    span_map = build_span_map([args.state_train, args.state_test])
    recs = [{"content": str(r["content"]), "label": int(r["toxic"]), "spans": span_map.get(str(r["content"]), [])} for r in val_rows]
    loader = DataLoader(XDataset(recs, tok, 128), batch_size=16, shuffle=False, collate_fn=lambda b: collate(b, tok))
    cs, ys = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        cs.append(out["c"].float().cpu().numpy())
        ys.extend(batch["labels"].cpu().tolist())
    c = np.concatenate(cs, axis=0)
    y = np.array(ys)

    llm = {str(r["text"]): r for r in [json.loads(l) for l in args.llm_val.read_text(encoding="utf-8").splitlines() if l.strip()]}
    keep = [i for i, r in enumerate(recs) if r["content"] in llm]
    c = c[keep]
    y = y[keep]
    pl = np.array([float(llm[recs[i]["content"]]["prob"]) for i in keep])
    llm_pred = (pl >= 0.5).astype(int)
    llm_correct = (llm_pred == y).astype(int)

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    auc = cross_val_score(clf, c, llm_correct, cv=cv, scoring="roc_auc")
    out = {"n": int(len(y)), "llm_accuracy": float(np.mean(llm_correct)), "llm_correct_auc_from_concepts": float(auc.mean()), "auc_std": float(auc.std())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
