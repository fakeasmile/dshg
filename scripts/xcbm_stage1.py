r"""Stage 1: X-CBM with exclusion-restricted evidence view.

This is the first implementation of the proposed architecture:

    full text  -> h_cls ----------------------+
                                               +--> c (K-d subspace) --> f(c)
    full text  -> span attention -> e --------+
                                               +--> r (orthogonal) ----> g(r)
    logits = f(c) + g(r)

The evidence view e has no direct residual path to the label; the full view h_cls
does, but its residual is constrained to be orthogonal to the concept subspace.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_omp = os.environ.get("OMP_NUM_THREADS")
if _omp is not None:
    _s = _omp.strip()
    if not _s.isdigit() or int(_s) <= 0:
        os.environ.pop("OMP_NUM_THREADS", None)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import extract_state_gold, find_substring_spans, merge_spans  # noqa: E402

TOPIC2ID = {"race": 0, "gender": 1, "region": 2, "lgbt": 3}
IGNORE = -100
N_TOPIC, N_TYPE, N_EXPR, N_TARGET = 4, 3, 4, 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    p.add_argument("--test", type=Path, default=Path("data/raw/TOXICN/test.json"))
    p.add_argument("--state_train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    p.add_argument("--state_test", type=Path, default=Path("data/raw/STATE-ToxiCN/test.json"))
    p.add_argument("--llm_extract", type=Path, default=None, help="JSONL from run_llm_lora_extract.py")
    p.add_argument("--llm_span_mode", choices=["fill", "merge", "replace"], default="fill")
    p.add_argument("--cold_train", type=Path, default=Path("data/raw/COLD/train.csv"))
    p.add_argument("--chsd_train", type=Path, default=Path("data/raw/CHSD/train.json"))
    p.add_argument("--external", nargs="*", default=[], choices=["cold", "chsd"])
    p.add_argument("--augment", type=Path, default=None, help="JSONL of LLM counterfactuals for data augmentation")
    p.add_argument("--augment_types", type=str, default="target_swap,predicate_flip,paraphrase")
    p.add_argument("--teacher_train", type=Path, default=None, help="JSONL with text/prob from the LLM classifier")
    p.add_argument("--teacher_weight", type=float, default=0.5)
    p.add_argument("--teacher_temp", type=float, default=1.0, help="distillation temperature")
    p.add_argument("--model_path", type=Path, default=Path("D:/models/chinese-roberta-wwm-ext"))
    p.add_argument("--out_dir", type=Path, default=Path("results/xcbm_stage1"))
    p.add_argument("--variant", choices=["full", "lora"], default="full")
    p.add_argument("--K", type=int, default=64, help="concept subspace size")
    p.add_argument("--n_heads", type=int, default=1, help="multi-head concept attention")
    p.add_argument("--R", type=int, default=64, help="residual rank")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--fold", type=int, default=-1, help="if >=0, use stratified k-fold")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--model_seed", type=int, default=None, help="separate init/shuffle seed; data split still uses --seed")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--span_weight", type=float, default=0.3)
    p.add_argument("--aux_weight", type=float, default=0.0, help="auxiliary topic/type/expression/target loss")
    p.add_argument("--topic_conditioned", action="store_true", help="topic-conditioned concept subspaces")
    p.add_argument("--topic_experts", action="store_true", help="per-topic concept experts with mixture logits")
    p.add_argument("--uniform_subspaces", action="store_true", help="average multiple concept subspaces without a gate")
    p.add_argument("--n_subspaces", type=int, default=4)
    p.add_argument("--gate_weight", type=float, default=0.1, help="topic gate CE weight")
    p.add_argument("--gate_dropout", type=float, default=0.0, help="randomly replace gate with uniform during training")
    p.add_argument("--div_weight", type=float, default=0.0, help="subspace diversity regularizer")
    p.add_argument("--expert_weight", type=float, default=0.2, help="per-topic expert CE weight")
    p.add_argument("--suff_weight", type=float, default=0.5)
    p.add_argument("--cons_weight", type=float, default=0.1)
    p.add_argument("--orth_weight", type=float, default=0.01)
    p.add_argument("--int_weight", type=float, default=0.2)
    p.add_argument("--adv_weight", type=float, default=0.05)
    p.add_argument("--res_weight", type=float, default=1e-4)
    p.add_argument("--span_pos_weight", type=float, default=3.0)
    p.add_argument("--span_source", choices=["both", "state_train"], default="both", help="which STATE split supplies span supervision")
    p.add_argument("--no_residual", action="store_true", help="concept-only warm-up / ablation")
    p.add_argument("--evidence_only", action="store_true", help="c is inferred from the evidence view only")
    p.add_argument("--ema", action="store_true", help="evaluate an exponential moving average of weights")
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--limit", type=int, default=0, help="debug only")
    p.add_argument("--eval_test", action="store_true", help="only after freeze")
    p.add_argument("--cpu", action="store_true", help="debug only")
    p.add_argument("--init_from", type=Path, default=None, help="initialize from a same-K checkpoint")
    p.add_argument("--train_all", action="store_true", help="retrain on all train rows with fixed epochs; no val")
    p.add_argument("--threshold", type=float, default=0.59, help="threshold to use with --train_all --eval_test")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_train_val(rows: List[Dict[str, Any]], ratio: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    by_label: Dict[int, List[Dict[str, Any]]] = {0: [], 1: []}
    for r in rows:
        by_label[int(r["toxic"])].append(r)
    train, val = [], []
    for label, items in by_label.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * ratio)))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def split_kfold(rows: List[Dict[str, Any]], fold: int, n_folds: int, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    by_label: Dict[int, List[Dict[str, Any]]] = {0: [], 1: []}
    for r in rows:
        by_label[int(r["toxic"])].append(r)
    train, val = [], []
    for label, items in by_label.items():
        rng.shuffle(items)
        for i, r in enumerate(items):
            (val if i % n_folds == fold else train).append(r)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def build_span_map(paths: Sequence[Path]) -> Dict[str, List[Tuple[int, int]]]:
    out: Dict[str, List[Tuple[int, int]]] = {}
    for path in paths:
        if not path.exists():
            continue
        for rec in load_json(path):
            text = str(rec.get("content", ""))
            if not text:
                continue
            spans = extract_state_gold(rec)
            if text in out:
                out[text] = merge_spans(list(out[text]) + spans)
            else:
                out[text] = spans
    return out


def load_llm_spans(path: Path) -> Dict[str, List[Tuple[int, int]]]:
    out: Dict[str, List[Tuple[int, int]]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            text = str(r.get("text", ""))
            pred = r.get("pred")
            if not text or not isinstance(pred, dict):
                continue
            spans: List[Tuple[int, int]] = []
            for q in pred.get("targets", []) or []:
                if not isinstance(q, dict):
                    continue
                for key in ("target", "argument"):
                    value = q.get(key)
                    if isinstance(value, str) and value.strip():
                        spans.extend(find_substring_spans(text, value.strip()))
            if spans:
                out[text] = merge_spans(spans)
    return out


def load_external(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for kind in args.external:
        if kind == "cold":
            import csv

            with open(args.cold_train, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    text = str(r.get("TEXT", "")).strip()
                    if text:
                        rows.append({"content": text, "label": int(r.get("label", 0)), "topic": str(r.get("topic", ""))})
        elif kind == "chsd":
            for r in load_json(args.chsd_train):
                text = str(r.get("content", "")).strip()
                if text:
                    rows.append({"content": text, "label": int(r.get("toxic", 0)), "topic": ""})
    return rows


class XDataset(Dataset):
    def __init__(self, recs: List[Dict[str, Any]], tokenizer, max_length: int):
        self.recs = recs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.recs[idx]
        text = r["content"]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_attention_mask=True,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")
        spans = r.get("spans", [])
        span_mask = [0] * len(offsets)
        if spans:
            for i, (s, e) in enumerate(offsets):
                if s == e:
                    continue
                for a, b in spans:
                    if s < b and a < e:
                        span_mask[i] = 1
                        break
        item = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(r["label"]), dtype=torch.long)
        item["span_mask"] = torch.tensor(span_mask, dtype=torch.float32)
        item["has_span"] = torch.tensor(1.0 if any(span_mask) else 0.0, dtype=torch.float32)
        topic = r.get("topic", IGNORE)
        if isinstance(topic, str):
            topic = TOPIC2ID.get(topic.strip().lower(), IGNORE)
        item["topic"] = torch.tensor(int(topic), dtype=torch.long)
        item["toxic_type"] = torch.tensor(int(r.get("toxic_type", IGNORE)), dtype=torch.long)
        item["expression"] = torch.tensor(int(r.get("expression", IGNORE)), dtype=torch.long)
        item["target"] = torch.tensor([int(x) for x in r.get("target", [IGNORE] * N_TARGET)], dtype=torch.float32)
        item["teacher_prob"] = torch.tensor(float(r.get("teacher_prob", -1.0)), dtype=torch.float32)
        return item


def collate(batch: List[Dict[str, Any]], tokenizer) -> Dict[str, torch.Tensor]:
    keys = ["input_ids", "attention_mask"]
    if "token_type_ids" in batch[0]:
        keys.append("token_type_ids")
    feats = [{k: b[k].tolist() for k in keys} for b in batch]
    out = tokenizer.pad(feats, padding=True, return_tensors="pt")
    out["labels"] = torch.stack([b["labels"] for b in batch])
    max_len = out["input_ids"].size(1)
    span_mask = torch.zeros(len(batch), max_len, dtype=torch.float32)
    for i, b in enumerate(batch):
        n = min(max_len, b["span_mask"].numel())
        span_mask[i, :n] = b["span_mask"][:n]
    out["span_mask"] = span_mask
    out["has_span"] = torch.stack([b["has_span"] for b in batch])
    out["topic"] = torch.stack([b["topic"] for b in batch])
    out["toxic_type"] = torch.stack([b["toxic_type"] for b in batch])
    out["expression"] = torch.stack([b["expression"] for b in batch])
    out["target"] = torch.stack([b["target"] for b in batch])
    out["teacher_prob"] = torch.stack([b["teacher_prob"] for b in batch])
    return out


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for pe, pm in zip(ema_model.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)
    for be, bm in zip(ema_model.buffers(), model.buffers()):
        be.copy_(bm)


class XCBM(nn.Module):
    def __init__(self, backbone, hidden_size: int, K: int, R: int, dropout: float = 0.1, use_residual: bool = True, evidence_only: bool = False, use_aux: bool = False, topic_conditioned: bool = False, topic_experts: bool = False, uniform_subspaces: bool = False, n_subspaces: int = 4, n_topics: int = N_TOPIC, n_heads: int = 1, gate_dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.use_residual = use_residual
        self.evidence_only = evidence_only
        self.use_aux = use_aux
        self.topic_conditioned = topic_conditioned
        self.topic_experts = topic_experts
        self.uniform_subspaces = uniform_subspaces
        self.gate_dropout = gate_dropout
        self.n_heads = n_heads
        self.span_score = nn.Linear(hidden_size, n_heads)
        concept_in = hidden_size + n_heads * hidden_size
        self.W_c = nn.Linear(concept_in, K)
        if topic_conditioned or uniform_subspaces:
            n_sub = n_subspaces if uniform_subspaces else n_topics
            self.W_c_topics = nn.ModuleList([nn.Linear(concept_in, K) for _ in range(n_sub)])
            if topic_conditioned:
                self.topic_gate = nn.Linear(hidden_size, n_topics)
        if topic_experts:
            self.f_topics = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(K, hidden_size),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_size, 2),
                    )
                    for _ in range(n_topics)
                ]
            )
        self.W_e = nn.Linear(hidden_size, K, bias=False)
        self.W_h = nn.Linear(hidden_size, K, bias=False)
        self.f = nn.Sequential(
            nn.Linear(K, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )
        self.W_r = nn.Linear(hidden_size, R, bias=False)
        self.g = nn.Sequential(
            nn.Linear(R, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )
        self.probe = nn.Linear(R, K)
        if use_aux:
            self.topic_head = nn.Linear(hidden_size, N_TOPIC)
            self.type_head = nn.Linear(hidden_size, N_TYPE)
            self.expr_head = nn.Linear(hidden_size, N_EXPR)
            self.target_head = nn.Linear(hidden_size, N_TARGET)
        self.hidden_size = hidden_size

    def forward(self, topic_override=None, **batch) -> Dict[str, torch.Tensor]:
        out = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch.get("token_type_ids"),
        )
        h_seq = out.last_hidden_state
        h_cls = h_seq[:, 0, :]

        # Evidence attention: mask padding and special tokens.
        valid = batch["attention_mask"].bool()
        special = torch.zeros_like(valid)
        special[:, 0] = True
        if h_seq.size(1) > 1:
            special[:, -1] = True
        valid = valid & (~special)
        scores_all = self.span_score(h_seq)
        scores_all = scores_all.masked_fill(~valid.unsqueeze(-1), -1e4)
        alpha_all = torch.softmax(scores_all, dim=1)
        e_heads = torch.einsum("blm,blh->bmh", alpha_all, h_seq)
        e = e_heads.mean(dim=1)
        scores = scores_all.mean(dim=-1)
        alpha = alpha_all.mean(dim=-1)

        z = torch.cat([h_cls, e_heads.reshape(e_heads.size(0), -1)], dim=-1)
        if self.evidence_only:
            c = self.W_e(e)
            gate = None
            c_topics = None
        elif self.uniform_subspaces:
            c_topics = torch.stack([W(z) for W in self.W_c_topics], dim=1)
            c = c_topics.mean(dim=1)
            gate = None
        elif self.topic_conditioned:
            if topic_override is not None:
                gate = nn.functional.one_hot(topic_override.clamp_min(0), num_classes=self.topic_gate.out_features).float()
            else:
                gate = torch.softmax(self.topic_gate(h_cls), dim=-1)
            if self.training and self.gate_dropout > 0:
                m = (torch.rand(gate.size(0), 1, device=gate.device) < self.gate_dropout).float()
                uniform = torch.full_like(gate, 1.0 / gate.size(1))
                gate = m * uniform + (1.0 - m) * gate
            c_topics = torch.stack([self.W_c_topics[t](z) for t in range(gate.size(1))], dim=1)
            c = (gate.unsqueeze(-1) * c_topics).sum(dim=1)
        else:
            c = self.W_c(z)
            gate = None
            c_topics = None
        c_e = self.W_e(e)
        c_h = self.W_h(h_cls)

        logits_c = self.f(c)
        logits_topics = None
        if self.topic_experts and c_topics is not None:
            logits_topics = torch.stack([self.f_topics[t](c_topics[:, t]) for t in range(c_topics.size(1))], dim=1)
            logits_c = (gate.unsqueeze(-1) * logits_topics).sum(dim=1)
        r = self.W_r(h_cls)
        logits_r = self.g(r)
        logits = logits_c + logits_r if self.use_residual else logits_c
        aux = {}
        if self.use_aux:
            aux = {
                "topic": self.topic_head(h_cls),
                "type": self.type_head(h_cls),
                "expr": self.expr_head(h_cls),
                "target": self.target_head(h_cls),
            }
        return {
            "logits": logits,
            "logits_c": logits_c,
            "logits_r": logits_r,
            "logits_topics": logits_topics,
            "c": c,
            "c_topics": c_topics,
            "c_e": c_e,
            "c_h": c_h,
            "r": r,
            "h_cls": h_cls,
            "alpha": alpha,
            "scores": scores,
            "span_mask": batch["span_mask"],
            "has_span": batch["has_span"],
            "aux": aux,
            "gate": gate,
        }


def masked_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if (labels != IGNORE).sum() == 0:
        return logits.sum() * 0.0
    return nn.functional.cross_entropy(logits, labels, ignore_index=IGNORE)


def masked_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    mask = labels != IGNORE
    if mask.sum() == 0:
        return logits.sum() * 0.0
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], labels[mask])


def compute_loss(model: nn.Module, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], args: argparse.Namespace) -> Tuple[torch.Tensor, Dict[str, float]]:
    y = batch["labels"]
    task = nn.functional.cross_entropy(out["logits"], y)
    suff = nn.functional.cross_entropy(out["logits_c"], y)

    cons = (
        nn.functional.mse_loss(out["c_e"], out["c_h"])
        + nn.functional.mse_loss(out["c"], out["c_e"])
        + nn.functional.mse_loss(out["c"], out["c_h"])
    ) / 3.0

    span_mask = out["span_mask"]
    has = out["has_span"] > 0.5
    if has.any():
        logits = out["scores"][has]
        target = span_mask[has]
        pos_weight = torch.tensor([args.span_pos_weight], device=logits.device)
        span_bce = nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        alpha = out["alpha"][has]
        mass = (alpha * target).sum(dim=1)
        recall = mass / target.sum(dim=1).clamp_min(1.0)
        precision = mass / alpha.sum(dim=1).clamp_min(1e-6)
        span_mass = (-torch.log(recall + 1e-6) - torch.log(precision + 1e-6)).mean()
        span = span_bce + span_mass
    else:
        span = out["scores"].sum() * 0.0

    aux_loss = out["c"].sum() * 0.0
    if getattr(model, "use_aux", False) and args.aux_weight > 0:
        aux_loss = (
            masked_ce(out["aux"]["topic"], batch["topic"])
            + masked_ce(out["aux"]["type"], batch["toxic_type"])
            + masked_ce(out["aux"]["expr"], batch["expression"])
            + masked_bce(out["aux"]["target"], batch["target"])
        ) / 4.0

    teacher_loss = out["c"].sum() * 0.0
    if args.teacher_weight > 0 and "teacher_prob" in batch:
        tp = batch["teacher_prob"]
        mask = tp >= 0
        if mask.any():
            p = tp[mask].clamp(1e-6, 1 - 1e-6)
            soft = torch.stack([1.0 - p, p], dim=1)
            temp = max(1e-6, float(args.teacher_temp))
            logp = nn.functional.log_softmax(out["logits"][mask] / temp, dim=-1)
            teacher_loss = -(soft * logp).sum(dim=1).mean() * (temp * temp)

    gate_loss = out["c"].sum() * 0.0
    if getattr(model, "topic_conditioned", False) and out.get("gate") is not None:
        gate_loss = masked_ce(out["gate"], batch["topic"])

    expert_loss = out["c"].sum() * 0.0
    if getattr(model, "topic_experts", False) and out.get("logits_topics") is not None:
        topic = batch["topic"]
        mask = topic != IGNORE
        if mask.any():
            sel = out["logits_topics"][torch.arange(topic.size(0), device=topic.device), topic.clamp_min(0)]
            expert_loss = nn.functional.cross_entropy(sel[mask], y[mask])

    div_loss = out["c"].sum() * 0.0
    if args.div_weight > 0 and out.get("c_topics") is not None:
        ct = nn.functional.normalize(out["c_topics"], dim=-1)
        sim = torch.bmm(ct, ct.transpose(1, 2))
        eye = torch.eye(sim.size(1), device=sim.device).unsqueeze(0)
        div_loss = ((sim - eye) ** 2).mean()

    # Orthogonality between the h_cls part of W_c and W_r.
    if model.use_residual:
        if model.evidence_only:
            Wc = model.W_e.weight
        else:
            Wc = model.W_c.weight[:, : model.hidden_size]
        Wr = model.W_r.weight
        orth = torch.matmul(Wc, Wr.t()).pow(2).mean()

        # Donor intervention: f(c_donor) + g(r_original) should predict donor label.
        perm = torch.randperm(y.size(0), device=y.device)
        logits_donor = model.f(out["c"][perm]) + out["logits_r"]
        inter = nn.functional.cross_entropy(logits_donor, y[perm])

        # Adversarial probe: r should not linearly recover c.
        c_pred = model.probe(GradReverse.apply(out["r"], 0.1))
        adv = nn.functional.mse_loss(c_pred, out["c"].detach())

        res = out["r"].pow(2).mean()
    else:
        zero = out["c"].sum() * 0.0
        orth = zero
        inter = zero
        adv = zero
        res = zero
    loss = (
        task
        + args.suff_weight * suff
        + args.cons_weight * cons
        + args.span_weight * span
        + args.orth_weight * orth
        + args.int_weight * inter
        + args.adv_weight * adv
        + args.res_weight * res
        + args.aux_weight * aux_loss
        + args.teacher_weight * teacher_loss
        + args.gate_weight * gate_loss
        + args.expert_weight * expert_loss
        + args.div_weight * div_loss
    )
    parts = {
        "task": float(task.detach().cpu()),
        "suff": float(suff.detach().cpu()),
        "cons": float(cons.detach().cpu()),
        "span": float(span.detach().cpu()),
        "aux": float(aux_loss.detach().cpu()),
        "teacher": float(teacher_loss.detach().cpu()),
        "gate": float(gate_loss.detach().cpu()),
        "expert": float(expert_loss.detach().cpu()),
        "div": float(div_loss.detach().cpu()),
        "orth": float(orth.detach().cpu()),
        "inter": float(inter.detach().cpu()),
        "adv": float(adv.detach().cpu()),
        "res": float(res.detach().cpu()),
    }
    return loss, parts


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, Any]:
    model.eval()
    ys, p_full, p_c, p_r = [], [], [], []
    span_mass_recall, span_mass_precision, span_n = [], [], 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        prob = torch.softmax(out["logits"], dim=-1)[:, 1]
        prob_c = torch.softmax(out["logits_c"], dim=-1)[:, 1]
        prob_r = torch.softmax(out["logits_r"], dim=-1)[:, 1]
        ys.extend(batch["labels"].detach().cpu().tolist())
        p_full.extend(prob.detach().float().cpu().tolist())
        p_c.extend(prob_c.detach().float().cpu().tolist())
        p_r.extend(prob_r.detach().float().cpu().tolist())
        has = batch["has_span"] > 0.5
        if has.any():
            alpha = out["alpha"][has]
            mask = batch["span_mask"][has] > 0.5
            mass = alpha * mask.float()
            rec = mass.sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)
            prec = mass.sum(dim=1) / alpha.sum(dim=1).clamp_min(1e-8)
            span_mass_recall.extend(rec.detach().cpu().tolist())
            span_mass_precision.extend(prec.detach().cpu().tolist())
            span_n += int(has.sum())
    return {
        "y": ys,
        "p_full": p_full,
        "p_c": p_c,
        "p_r": p_r,
        "span_mass_recall": span_mass_recall,
        "span_mass_precision": span_mass_precision,
        "span_n": span_n,
    }


def metrics(ys: List[int], ps: List[float], threshold: float = 0.5) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    pred = [1 if p >= threshold else 0 for p in ps]
    return {
        "n": len(ys),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(ys, pred)),
        "macro_f1": float(f1_score(ys, pred, average="macro")),
        "auc": float(roc_auc_score(ys, ps)),
        "pos_rate": float(sum(ys) / max(1, len(ys))),
    }


def best_threshold(ys: List[int], ps: List[float], steps: int = 51) -> Tuple[float, Dict[str, float]]:
    from sklearn.metrics import f1_score

    best_t, best_f1 = 0.5, -1.0
    for i in range(steps):
        t = 0.25 + 0.5 * i / max(1, steps - 1)
        f1 = float(f1_score(ys, [1 if p >= t else 0 for p in ps], average="macro"))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, metrics(ys, ps, best_t)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} variant={args.variant} K={args.K} R={args.R}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    base = AutoModel.from_pretrained(str(args.model_path))
    if args.variant == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["query", "value"],
            bias="none",
        )
        backbone = get_peft_model(base, lora_cfg)
    else:
        backbone = base
    set_seed(args.model_seed if args.model_seed is not None else args.seed)
    model = XCBM(backbone, base.config.hidden_size, args.K, args.R, use_residual=not args.no_residual, evidence_only=args.evidence_only, use_aux=args.aux_weight > 0, topic_conditioned=args.topic_conditioned, topic_experts=args.topic_experts, uniform_subspaces=args.uniform_subspaces, n_subspaces=args.n_subspaces, n_heads=args.n_heads, gate_dropout=args.gate_dropout).to(device)
    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"initialized from {args.init_from} (epoch {ckpt.get('epoch', '?')})")
    if hasattr(model.backbone, "print_trainable_parameters"):
        model.backbone.print_trainable_parameters()
    ema_model = None
    if args.ema:
        ema_model = copy.deepcopy(model).to(device)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_model.eval()

    raw_train = load_json(args.train)
    if args.train_all:
        train_rows, val_rows = list(raw_train), []
    elif args.fold >= 0:
        train_rows, val_rows = split_kfold(raw_train, args.fold, args.n_folds, args.seed)
    else:
        train_rows, val_rows = split_train_val(raw_train, args.val_ratio, args.seed)
    span_paths = [args.state_train] if args.span_source == "state_train" else [args.state_train, args.state_test]
    span_map = build_span_map(span_paths)
    llm_map = load_llm_spans(args.llm_extract) if args.llm_extract is not None else {}
    if llm_map:
        print(f"llm span map: {len(llm_map)} texts")
    for r in train_rows + val_rows:
        text = str(r.get("content", ""))
        state_spans = span_map.get(text, [])
        llm_spans = llm_map.get(text, [])
        if args.llm_span_mode == "merge":
            spans = merge_spans(list(state_spans) + list(llm_spans))
        elif args.llm_span_mode == "replace":
            spans = llm_spans or state_spans
        else:
            spans = state_spans or llm_spans
        r["spans"] = spans
        r["label"] = int(r.get("toxic", 0))

    train_recs = [
        {
            "content": str(r["content"]),
            "label": int(r["label"]),
            "spans": r["spans"],
            "topic": r.get("topic", IGNORE),
            "toxic_type": r.get("toxic_type", IGNORE),
            "expression": r.get("expression", IGNORE),
            "target": r.get("target", [IGNORE] * N_TARGET),
        }
        for r in train_rows
    ]
    ext_rows = load_external(args)
    for r in ext_rows:
        train_recs.append({"content": r["content"], "label": r["label"], "spans": []})
    aug_rows = []
    if args.augment is not None and args.augment.exists():
        allowed = {t.strip() for t in args.augment_types.split(",") if t.strip()}
        with open(args.augment, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                typ = str(r.get("type", ""))
                gen = str(r.get("generated", "")).strip()
                if typ not in allowed or not gen:
                    continue
                y = 1 if typ == "target_swap" else (0 if typ == "predicate_flip" else int(r.get("label_orig", 1)))
                aug_rows.append({"content": gen, "label": y, "spans": []})
        train_recs.extend(aug_rows)
    teacher_n = 0
    if args.teacher_train is not None and args.teacher_train.exists():
        tmap = {}
        with open(args.teacher_train, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                tmap[str(r["text"])] = float(r["prob"])
        for rec in train_recs:
            p = tmap.get(rec["content"])
            rec["teacher_prob"] = p if p is not None else -1.0
            teacher_n += int(p is not None)
        print(f"teacher matched: {teacher_n}/{len(train_recs)}")
    val_recs = [
        {
            "content": str(r["content"]),
            "label": int(r["label"]),
            "spans": r["spans"],
            "topic": r.get("topic", IGNORE),
            "toxic_type": r.get("toxic_type", IGNORE),
            "expression": r.get("expression", IGNORE),
            "target": r.get("target", [IGNORE] * N_TARGET),
        }
        for r in val_rows
    ]
    if args.limit:
        train_recs = train_recs[: args.limit]
        val_recs = val_recs[: max(1, args.limit // 5)]
    n_span = sum(1 for r in train_recs if r["spans"])
    print(f"train={len(train_recs)} val={len(val_recs)} with_spans={n_span} external={len(ext_rows)} augment={len(aug_rows)}")

    train_loader = DataLoader(
        XDataset(train_recs, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer),
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        XDataset(val_recs, tokenizer, args.max_length),
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=lambda b: collate(b, tokenizer),
        num_workers=0,
        pin_memory=True,
    )

    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = max(1, updates_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    out_dir = args.out_dir / f"K{args.K}_R{args.R}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_epoch = -1
    best_kind = "raw"
    history: List[Dict[str, Any]] = []

    from tqdm import tqdm

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        n_seen = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False, mininterval=30.0, dynamic_ncols=False, ncols=100)
        for step, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(**batch)
                loss, parts = compute_loss(model, out, batch, args)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            running += float(loss.detach().cpu()) * args.grad_accum
            n_seen += 1
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema_model is not None:
                    update_ema(ema_model, model, args.ema_decay)
        if args.train_all:
            torch.save(
                {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "args": vars(args), "epoch": epoch, "kind": "raw"},
                out_dir / "best.pt",
            )
            history.append({"epoch": epoch, "train_loss": running / max(1, n_seen)})
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
            print(f"epoch {epoch}: train_loss={running / max(1, n_seen):.4f} (train_all)")
            continue
        ev = evaluate(model, val_loader, device)
        used_ema = False
        if ema_model is not None:
            ev_ema = evaluate(ema_model, val_loader, device)
            f1_raw = metrics(ev["y"], ev["p_full"])["macro_f1"]
            f1_ema = metrics(ev_ema["y"], ev_ema["p_full"])["macro_f1"]
            if f1_ema > f1_raw:
                ev = ev_ema
                used_ema = True
        m = metrics(ev["y"], ev["p_full"])
        mc = metrics(ev["y"], ev["p_c"])
        mr = metrics(ev["y"], ev["p_r"])
        m["epoch"] = epoch
        m["train_loss"] = running / max(1, n_seen)
        m["used_ema"] = used_ema
        m["concept_only_f1"] = mc["macro_f1"]
        m["residual_only_f1"] = mr["macro_f1"]
        m["span_mass_recall"] = float(np.mean(ev["span_mass_recall"])) if ev["span_mass_recall"] else 0.0
        m["span_mass_precision"] = float(np.mean(ev["span_mass_precision"])) if ev["span_mass_precision"] else 0.0
        m["span_n"] = ev["span_n"]
        history.append(m)
        print(
            f"epoch {epoch}: full={m['macro_f1']:.4f} concept={m['concept_only_f1']:.4f} "
            f"residual={m['residual_only_f1']:.4f} auc={m['auc']:.4f} spanR={m['span_mass_recall']:.3f}"
        )
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_epoch = epoch
            best_kind = "ema" if used_ema else "raw"
            src = ema_model if used_ema else model
            torch.save({"model": {k: v.detach().cpu() for k, v in src.state_dict().items()}, "args": vars(args), "epoch": epoch, "kind": best_kind}, out_dir / "best.pt")
        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    if args.train_all:
        thr = float(args.threshold)
        m = {"n": 0, "train_all": True, "threshold": thr, "best_epoch": args.epochs}
        with open(out_dir / "val_metrics.json", "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        print(f"train_all: {args.epochs} epochs, checkpoint saved; threshold={thr}")
    else:
        ev = evaluate(model, val_loader, device)
        thr, m = best_threshold(ev["y"], ev["p_full"])
        m["best_epoch"] = best_epoch
        m["best_kind"] = best_kind
        m["concept_only_f1"] = metrics(ev["y"], ev["p_c"], thr)["macro_f1"]
        m["residual_only_f1"] = metrics(ev["y"], ev["p_r"], thr)["macro_f1"]
        m["val_f1_at_0.5"] = metrics(ev["y"], ev["p_full"], 0.5)["macro_f1"]
        m["span_mass_recall"] = float(np.mean(ev["span_mass_recall"])) if ev["span_mass_recall"] else 0.0
        m["span_mass_precision"] = float(np.mean(ev["span_mass_precision"])) if ev["span_mass_precision"] else 0.0
        with open(out_dir / "val_metrics.json", "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        with open(out_dir / "val_predictions.jsonl", "w", encoding="utf-8") as f:
            for rec, y, p, pc, pr in zip(val_recs, ev["y"], ev["p_full"], ev["p_c"], ev["p_r"]):
                f.write(json.dumps({"content": rec["content"], "label": y, "p_full": p, "p_concept": pc, "p_residual": pr}, ensure_ascii=False) + "\n")
        print(f"best val full={m['macro_f1']:.4f} concept={m['concept_only_f1']:.4f} residual={m['residual_only_f1']:.4f} at epoch {best_epoch}")

    if args.eval_test:
        test_rows = load_json(args.test)
        for r in test_rows:
            r["spans"] = span_map.get(str(r.get("content", "")), [])
            r["label"] = int(r.get("toxic", 0))
        test_recs = [{"content": str(r["content"]), "label": int(r["label"]), "spans": r["spans"]} for r in test_rows]
        test_loader = DataLoader(
            XDataset(test_recs, tokenizer, args.max_length),
            batch_size=args.batch_size * 2,
            shuffle=False,
            collate_fn=lambda b: collate(b, tokenizer),
            num_workers=0,
            pin_memory=True,
        )
        ev = evaluate(model, test_loader, device)
        tm = metrics(ev["y"], ev["p_full"], thr)
        with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(tm, f, ensure_ascii=False, indent=2)
        print(f"TEST full={tm['macro_f1']:.4f} auc={tm['auc']:.4f}")


if __name__ == "__main__":
    main()
