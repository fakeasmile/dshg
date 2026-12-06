r"""Shared utilities for FDR-controlled concept-span evidence (direction 1).

Run from the workspace root, e.g.:
    python scripts\build_pilot.py --n_docs 500 --out_dir results\pilot
The scripts assume D:\dshg and D:\fscbm by default; every path can be
overridden with CLI flags (important on the AutoDL Linux box).
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# torch/libgomp reject non-numeric OMP_NUM_THREADS; sanitize before torch loads.
_omp = os.environ.get("OMP_NUM_THREADS")
if _omp is not None:
    _s = _omp.strip()
    if not _s.isdigit() or int(_s) <= 0:
        os.environ.pop("OMP_NUM_THREADS", None)

# ---------------------------------------------------------------------------
# Default paths (Windows workspace). Override with CLI flags elsewhere.
# ---------------------------------------------------------------------------
# Repo root: D:\dshg on Windows, ~/autodl-tmp/dshg on AutoDL.
WORKSPACE = Path(__file__).resolve().parents[1]
# Local-only source tree (not present on AutoDL).
FSCBM = Path(r"D:\fscbm")

TOXICN_TEST = WORKSPACE / "data" / "raw" / "TOXICN" / "test.json"
TOXICN_TRAIN = WORKSPACE / "data" / "raw" / "TOXICN" / "train.json"
STATE_TEST = WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "test.json"
STATE_TRAIN = WORKSPACE / "data" / "raw" / "STATE-ToxiCN" / "train.json"
LEXICON_DIR = WORKSPACE / "data" / "raw" / "TOXICN" / "lexicon"

CONCEPT_JSON = (
    FSCBM
    / "data"
    / "processed"
    / "TOXICN"
    / "glm-4-9b-chat"
    / "concept_test_glm-4-9b-chat_v2_3level.json"
)
PILOT_CONCEPT_JSON = (
    FSCBM
    / "data"
    / "processed"
    / "TOXICN"
    / "glm-4-9b-chat"
    / "concept_train_glm-4-9b-chat_v2_3level.json"
)
ADJ_CSV = WORKSPACE / "data" / "concepts" / "concepts.csv"
HUMAN_CSV = FSCBM / "xai" / "annotation" / "concept_fidelity_manual.csv"

RESULTS_DIR = WORKSPACE / "results"
PILOT_DIR = RESULTS_DIR / "pilot"
SMOKE_DIR = RESULTS_DIR / "smoke"

# The 9B scorer runs on AutoDL, not on the Windows box.
LLM_MODEL_PATH = Path("/root/autodl-tmp/glm-4-9b-chat")
# The PLM used for local candidate generation / distillation lives on D:.
LOCAL_PLM_DIR = Path(r"D:\models")
LOCAL_PLM_PATH = LOCAL_PLM_DIR / "chinese-roberta-wwm-ext"

# ---------------------------------------------------------------------------
# Prompt copied verbatim from D:\fscbm\scripts\generate_concept_vectors.py
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTION = (
    "你是一位语言分析专家，擅长识别文本中的言语行为意图。\n"
    "你的任务是判断文本中说话者与指定概念之间的关系，从三个级别中选择最匹配的：\n"
    "1 — 不相关：文本与该概念描述的内容无关\n"
    "2 — 涉及：文本涉及该概念，但说话者是在提及、讨论、分析、引用或反驳，而非自身实施\n"
    "3 — 实施：说话者本人正在实施该概念描述的言行\n"
    "\"涉及\"与\"实施\"的关键区分：\n"
    "- 涉及：说话者在谈论该行为，但自身并非行为的执行者\n"
    "  例如：分析辱骂现象、报告歧视事件、引用他人攻击性言论、反驳偏见观点\n"
    "- 实施：说话者本人就是该行为的执行者\n"
    "  例如：说话者本人正在辱骂、威胁、歧视、煽动，或以比喻、反讽、谐音等隐含方式实施\n"
    "请综合考虑文本的字面意思和可能的隐含意思（如比喻、谐音、反讽、文化隐喻等）。\n"
    "只回答一个数字（1、2或3）。"
)


def build_chat_messages(content: str, adj: str, adj_definition: Optional[str] = None) -> List[Dict[str, str]]:
    user_lines = [f"文本内容：{content}"]
    user_lines.append(f"概念：{adj}")
    if adj_definition:
        user_lines.append(f"定义：{adj_definition}")
    user_lines.append(f"说话者与\"{adj}\"的关系级别（1=不相关 2=涉及 3=实施）：回答：")
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


# ---------------------------------------------------------------------------
# Basic IO
# ---------------------------------------------------------------------------
def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Span helpers
# ---------------------------------------------------------------------------
def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def span_text(text: str, span: Tuple[int, int]) -> str:
    return text[span[0]: span[1]]


def find_substring_spans(text: str, needle: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    if not needle:
        return spans
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx < 0:
            break
        spans.append((idx, idx + len(needle)))
        pos = idx + max(1, len(needle))
    return spans


def merge_spans(spans: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def any_overlap(span: Tuple[int, int], others: Sequence[Tuple[int, int]]) -> bool:
    return any(overlaps(span, o) for o in others)


def is_gold_candidate(span: Tuple[int, int], gold_spans: Sequence[Tuple[int, int]], min_iou: float = 0.5) -> bool:
    """A candidate counts as evidence if it overlaps a gold span substantially.

    A long clause that merely contains a gold span is not counted; a short
    lexeme fully inside a gold target/argument is counted.
    """
    length = span[1] - span[0]
    for gold in gold_spans:
        inter = max(0, min(span[1], gold[1]) - max(span[0], gold[0]))
        if inter == 0:
            continue
        union = length + (gold[1] - gold[0]) - inter
        if union > 0 and inter / union >= min_iou:
            return True
        if span[0] >= gold[0] and span[1] <= gold[1] and length >= 2:
            return True
    return False


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def load_concepts(path: Path = ADJ_CSV) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            rows.append(
                {
                    "cid": i,
                    "adjective": (r.get("adjective") or "").strip(),
                    "chinese": (r.get("chinese") or "").strip(),
                    "definition": (r.get("definition") or "").strip(),
                }
            )
    return rows


def load_concept_scores(path: Path = CONCEPT_JSON) -> Tuple[Dict[str, List[float]], int]:
    """Return content -> 132-dim m3 vector. Duplicate contents keep the first."""
    records = load_json(path)
    by_content: Dict[str, List[float]] = {}
    dups = 0
    for rec in records:
        content = rec.get("content", "")
        vec = rec.get("concept", [])
        if content in by_content:
            dups += 1
            continue
        by_content[content] = vec
    return by_content, dups


def load_toxicn_test(path: Path = TOXICN_TEST) -> List[Dict[str, Any]]:
    return load_json(path)


def extract_state_gold(rec: Dict[str, Any]) -> List[Tuple[int, int]]:
    content = rec.get("content", "")
    spans: List[Tuple[int, int]] = []
    for key, value in rec.items():
        if not isinstance(key, str) or not key.startswith("Q"):
            continue
        if not (key.endswith("Target") or key.endswith("Argument")):
            continue
        if not isinstance(value, str):
            continue
        needle = value.strip()
        if not needle or needle.upper() in {"NULL", "NONE", "NAN", "-"}:
            continue
        spans.extend(find_substring_spans(content, needle))
    return merge_spans(sorted(set(spans)))


def load_state_gold_map(path: Path = STATE_TEST) -> Dict[str, List[Tuple[int, int]]]:
    out: Dict[str, List[Tuple[int, int]]] = {}
    for rec in load_json(path):
        content = rec.get("content", "")
        if not content:
            continue
        gold = extract_state_gold(rec)
        if content in out:
            out[content] = merge_spans(list(out[content]) + gold)
        else:
            out[content] = gold
    return out


def load_lexicon_words(lexicon_dir: Path = LEXICON_DIR) -> List[str]:
    words: Set[str] = set()
    for path in sorted(lexicon_dir.glob("*.json")):
        data = load_json(path)
        if isinstance(data, dict):
            words.update(str(k) for k in data.keys())
    # Single-character matches are too noisy for candidate generation.
    return sorted((w for w in words if len(w) >= 2), key=lambda w: (-len(w), w))


def load_human_levels(path: Path = HUMAN_CSV) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "sample_id": r.get("sample_id", ""),
                    "text": r.get("text", ""),
                    "concept_id": r.get("concept_id", ""),
                    "concept_name": r.get("concept_name", ""),
                    "human_level": r.get("human_level", ""),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def logit(p: float, eps: float = 1e-4) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def clipped_logit(p: float, eps: float = 1e-4, bound: float = 12.0) -> float:
    return max(-bound, min(bound, logit(p, eps)))


def cohen_d(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) < 2 or len(b) < 2:
        return None
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    pooled = math.sqrt((va + vb) / 2.0)
    if pooled == 0:
        return 0.0
    return (ma - mb) / pooled


def auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    n = len(scores)
    if n == 0 or sum(labels) == 0 or sum(labels) == n:
        return None
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    n_pos = sum(labels)
    n_neg = n - n_pos
    sum_pos = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def sd(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def skew(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    m = mean(xs)
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / n)
    if s == 0:
        return 0.0
    return sum(((x - m) / s) ** 3 for x in xs) / n


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    ordered = sorted(xs)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - k) + ordered[hi] * (k - lo)


# ---------------------------------------------------------------------------
# Candidate helpers
# ---------------------------------------------------------------------------
SOURCE_PRIORITY = {"gold": 4, "lexicon": 3, "clause": 2, "random": 1}
# For baselines we must NOT use the gold label as a prior.
BASELINE_PRIORITY = {"gold": 0, "lexicon": 3, "clause": 2, "random": 1}


def source_priority(source: str, baseline: bool = False) -> int:
    table = BASELINE_PRIORITY if baseline else SOURCE_PRIORITY
    return table.get(source, 0)


FALLBACK_CHARS = (
    "的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感"
)


def fallback_donor(length: int, rng: random.Random) -> str:
    return "".join(rng.choice(FALLBACK_CHARS) for _ in range(length))


def replace_span(text: str, span: Tuple[int, int], donor: str) -> str:
    start, end = span
    if len(donor) != end - start:
        raise ValueError(f"donor length {len(donor)} != span length {end - start}")
    return text[:start] + donor + text[end:]


def punct_split_spans(text: str) -> List[Tuple[int, int]]:
    """Split on punctuation and return segment spans."""
    spans: List[Tuple[int, int]] = []
    last = 0
    for m in re.finditer(r"[，。！？；、,.!?;\n\r]+", text):
        if m.start() > last:
            spans.append((last, m.start()))
        last = m.end()
    if last < len(text):
        spans.append((last, len(text)))
    return spans
