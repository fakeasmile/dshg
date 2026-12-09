r"""Region utilities for evidence-bound concept bottlenecks.

A *region* is a character span in the input.  We consider five nested region
types per example:

  target   : the STATE Q*Target spans (falls back to argument/union/clause)
  argument : the STATE Q*Argument spans (falls back to target/union/clause)
  span     : the union of target and argument spans
  clause   : the punctuation-delimited clause(s) covering the spans
  sentence : the whole input

The model pools token states inside each region, so a concept assigned to a
region can only read that region (binding by construction).
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from common import find_substring_spans, load_json, merge_spans

Span = Tuple[int, int]
REGIONS = ["target", "argument", "span", "clause", "sentence"]
PUNCT_RE = re.compile(r"[，。！？；、,.!?;\n\r]+")


def clause_spans(text: str) -> List[Span]:
    spans: List[Span] = []
    last = 0
    for m in PUNCT_RE.finditer(text):
        if m.start() > last:
            spans.append((last, m.start()))
        last = m.end()
    if last < len(text):
        spans.append((last, len(text)))
    return spans


def covering_clause_spans(text: str, spans: Sequence[Span]) -> List[Span]:
    clauses = clause_spans(text)
    if not clauses:
        return [(0, len(text))]
    if not spans:
        return clauses
    picked = [c for c in clauses if any(c[0] < e and s < c[1] for s, e in spans)]
    if not picked:
        return clauses
    merged: List[Span] = []
    for s, e in sorted(picked):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def token_mask_from_char_spans(offsets: Sequence[Tuple[int, int]], char_spans: Sequence[Span]) -> np.ndarray:
    """Token mask: a token is inside a region if its offset overlaps the region."""
    n = len(offsets)
    mask = np.zeros(n, dtype=np.float32)
    for i, (a, b) in enumerate(offsets):
        if b <= a:  # special token
            continue
        for s, e in char_spans:
            if a < e and s < b:
                mask[i] = 1.0
                break
    return mask


def build_role_span_map(paths: Sequence) -> Dict[str, Dict[str, List[Span]]]:
    """content -> {'target': [...], 'argument': [...]} from the STATE records."""
    out: Dict[str, Dict[str, List[Span]]] = {}
    for path in paths:
        for rec in load_json(path):
            content = str(rec.get("content", ""))
            if not content:
                continue
            target: List[Span] = []
            argument: List[Span] = []
            for key, value in rec.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    continue
                needle = value.strip()
                if not needle or needle.upper() in {"NULL", "NONE", "NAN", "-"}:
                    continue
                if key.endswith("Target"):
                    target.extend(find_substring_spans(content, needle))
                elif key.endswith("Argument"):
                    argument.extend(find_substring_spans(content, needle))
            slot = out.setdefault(content, {"target": [], "argument": []})
            slot["target"] = merge_spans(list(slot["target"]) + target)
            slot["argument"] = merge_spans(list(slot["argument"]) + argument)
    return out


def build_token_masks(text: str, offsets: Sequence[Tuple[int, int]], roles: Dict[str, List[Span]]) -> Dict[str, np.ndarray]:
    target = list(roles.get("target", []))
    argument = list(roles.get("argument", []))
    union = merge_spans(target + argument)
    clauses = covering_clause_spans(text, union)
    if not target:
        target = argument or union or clauses
    if not argument:
        argument = target
    if not union:
        union = clauses
    masks = {
        "target": token_mask_from_char_spans(offsets, target),
        "argument": token_mask_from_char_spans(offsets, argument),
        "span": token_mask_from_char_spans(offsets, union),
        "clause": token_mask_from_char_spans(offsets, clauses),
        "sentence": token_mask_from_char_spans(offsets, [(0, len(text))]),
    }
    # fall back to the next coarser region if a mask was truncated away
    order = ["target", "argument", "span", "clause", "sentence"]
    for i, name in enumerate(order):
        if masks[name].sum() == 0:
            for nxt in order[i + 1 :]:
                if masks[nxt].sum() > 0:
                    masks[name] = masks[nxt].copy()
                    break
    if masks["sentence"].sum() == 0:
        masks["sentence"] = np.ones(len(offsets), dtype=np.float32)
    return masks


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def _join(text: str, spans: Sequence[Span]) -> str:
    return "，".join(text[s:e] for s, e in spans if e > s).strip()


def region_texts(text: str, roles: Dict[str, List[Span]]) -> Dict[str, str]:
    """Return the five region texts; every region is encoded in isolation."""
    target = list(roles.get("target", []))
    argument = list(roles.get("argument", []))
    union = merge_spans(target + argument)
    clauses = covering_clause_spans(text, union)
    if not target:
        target = argument or union or clauses
    if not argument:
        argument = target
    if not union:
        union = clauses
    texts = {
        "target": _join(text, target),
        "argument": _join(text, argument),
        "span": _join(text, union),
        "clause": _join(text, clauses),
        "sentence": text,
    }
    order = ["target", "argument", "span", "clause", "sentence"]
    for i, name in enumerate(order):
        if not texts[name]:
            for nxt in order[i + 1 :]:
                if texts[nxt]:
                    texts[name] = texts[nxt]
                    break
    for name in order:
        if not texts[name]:
            texts[name] = text
    return texts
