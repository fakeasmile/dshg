r"""Build pilot candidates, controls, donors and variant texts for direction 1.

Usage (defaults reproduce results\pilot):
    python scripts\build_pilot.py

Outputs:
    docs.jsonl        one row per selected ToxiCN train document
    candidates.jsonl  one row per (doc, concept, candidate span)
    views.jsonl       four variant texts per candidate row
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Make "common" importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FALLBACK_CHARS,
    LEXICON_DIR,
    PILOT_CONCEPT_JSON,
    PILOT_DIR,
    STATE_TRAIN,
    TOXICN_TEST,
    TOXICN_TRAIN,
    any_overlap,
    fallback_donor,
    find_substring_spans,
    is_gold_candidate,
    load_concept_scores,
    load_concepts,
    load_json,
    load_lexicon_words,
    load_state_gold_map,
    load_toxicn_test,
    merge_spans,
    overlaps,
    punct_split_spans,
    replace_span,
    source_priority,
    span_text,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build pilot candidates/views for FDR concept-span evidence")
    p.add_argument("--out_dir", type=Path, default=PILOT_DIR)
    p.add_argument("--toxicn_test", type=Path, default=TOXICN_TRAIN, help="document pool (pilot: train)")
    p.add_argument("--toxicn_train", type=Path, default=TOXICN_TEST, help="donor pool (pilot: test)")
    p.add_argument("--state_test", type=Path, default=STATE_TRAIN, help="gold annotations (pilot: STATE train)")
    p.add_argument("--concept_json", type=Path, default=PILOT_CONCEPT_JSON)
    p.add_argument("--lexicon_dir", type=Path, default=LEXICON_DIR)
    p.add_argument("--n_docs", type=int, default=500)
    p.add_argument("--max_concepts", type=int, default=5)
    p.add_argument("--max_candidates", type=int, default=8)
    p.add_argument("--gold_candidates", type=int, default=4, help="max STATE gold spans included in the candidate set")
    p.add_argument("--min_candidates", type=int, default=4)
    p.add_argument("--include_gold", type=int, default=1, help="1: include STATE gold spans as candidates (pilot only)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--donor_max_texts", type=int, default=2000)
    p.add_argument("--topics", type=str, default="", help="comma-separated filter, e.g. region,race")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Donor pool
# ---------------------------------------------------------------------------
def build_donor_pool(
    train_path: Path,
    lexicon_words: Sequence[str],
    max_texts: int,
    rng: random.Random,
) -> Dict[Tuple[str, int], List[str]]:
    pool: Dict[Tuple[str, int], List[str]] = defaultdict(list)
    if not train_path.exists():
        print(f"[warn] train file not found: {train_path}; donors will be fallback strings")
        return pool

    data = load_json(train_path)
    rng.shuffle(data)
    data = data[:max_texts]
    punctuation = set("，。！？；、,.!?;\n\r")
    for rec in data:
        text = rec.get("content", "")
        topic = rec.get("topic", "na") or "na"
        if not text or len(text) < 2:
            continue
        for length in range(1, 21):
            if len(text) < length:
                continue
            for _ in range(2):
                start = rng.randint(0, len(text) - length)
                donor = text[start: start + length]
                if any(ch in punctuation for ch in donor):
                    continue
                if any(word in donor for word in lexicon_words):
                    continue
                if len(donor) == length:
                    pool[(topic, length)].append(donor)
                    pool[("__any__", length)].append(donor)
    for key in list(pool.keys()):
        if len(pool[key]) > 2000:
            pool[key] = pool[key][:2000]
    return pool


def sample_donors(
    pool: Dict[Tuple[str, int], List[str]],
    topic: str,
    length: int,
    rng: random.Random,
) -> List[str]:
    candidates = pool.get((topic, length)) or pool.get(("__any__", length)) or []
    if len(candidates) >= 2:
        return rng.sample(candidates, 2)
    if len(candidates) == 1:
        d1 = candidates[0]
        d2 = fallback_donor(length, rng)
        return [d1, d2]
    return [fallback_donor(length, rng), fallback_donor(length, rng)]


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------
def lexicon_candidates(text: str, lexicon_words: Sequence[str], max_n: int = 3) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    seen = set()
    for word in lexicon_words:
        if len(word) > len(text):
            continue
        for start, end in find_substring_spans(text, word):
            key = (start, end)
            if key in seen:
                continue
            seen.add(key)
            out.append((start, end, "lexicon"))
    out.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    return out[:max_n]


def clause_candidates(text: str, max_n: int = 2) -> List[Tuple[int, int, str]]:
    spans = []
    for start, end in punct_split_spans(text):
        length = end - start
        if 2 <= length <= 20:
            spans.append((start, end, "clause"))
    spans.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    return spans[:max_n]


def random_candidates(
    text: str,
    n: int,
    gold_spans: Sequence[Tuple[int, int]],
    rng: random.Random,
    min_len: int = 3,
    max_len: int = 8,
) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    seen = set()
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        length = rng.randint(min_len, max_len)
        if len(text) < length:
            break
        start = rng.randint(0, len(text) - length)
        span = (start, start + length)
        if span in seen:
            continue
        if any_overlap(span, gold_spans):
            continue
        seen.add(span)
        out.append((start, start + length, "random"))
    return out


def gold_candidates(gold_spans: Sequence[Tuple[int, int]], max_n: int = 2) -> List[Tuple[int, int, str]]:
    spans = [(int(s), int(e), "gold") for s, e in gold_spans if 1 <= e - s <= 20]
    spans.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    return spans[:max_n]


def dedupe_candidates(cands: Sequence[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    best: Dict[Tuple[int, int], Tuple[int, int, str]] = {}
    for cand in cands:
        key = (cand[0], cand[1])
        if key not in best or source_priority(cand[2]) > source_priority(best[key][2]):
            best[key] = cand
    return sorted(best.values(), key=lambda x: (x[0], x[1]))


def find_control_span(
    text: str,
    cand: Tuple[int, int],
    gold_spans: Sequence[Tuple[int, int]],
    rng: random.Random,
) -> Optional[Tuple[int, int]]:
    length = cand[1] - cand[0]
    if length <= 0 or len(text) < length:
        return None
    valid = []
    for start in range(0, len(text) - length + 1):
        span = (start, start + length)
        if overlaps(span, cand):
            continue
        if any_overlap(span, gold_spans):
            continue
        valid.append(span)
    if not valid:
        return None
    return rng.choice(valid)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def top_concepts(vector: Sequence[float], concepts: Sequence[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    pairs = [(i, float(v)) for i, v in enumerate(vector) if i < len(concepts)]
    pairs.sort(key=lambda x: (-x[1], x[0]))
    out = []
    for cid, m3 in pairs[:k]:
        out.append({"cid": cid, "chinese": concepts[cid]["chinese"], "m3": m3})
    return out


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] loading data ...")
    concepts = load_concepts()
    concept_scores, dups = load_concept_scores(args.concept_json)
    toxicn = load_toxicn_test(args.toxicn_test)
    state_gold = load_state_gold_map(args.state_test)
    state_gold_stripped = {k.strip(): v for k, v in state_gold.items()}
    lexicon_words = load_lexicon_words(args.lexicon_dir)
    print(f"  concepts={len(concepts)}  concept_records={len(concept_scores)}  dups={dups}")
    print(f"  toxicn={len(toxicn)}  state_contents={len(state_gold)}  lexicon_words={len(lexicon_words)}")

    print("[2/5] building donor pool ...")
    donor_pool = build_donor_pool(args.toxicn_train, lexicon_words, args.donor_max_texts, rng)
    print(f"  donor keys={len(donor_pool)}")

    topic_filter = {t.strip() for t in args.topics.split(",") if t.strip()}
    indices = list(range(len(toxicn)))
    rng.shuffle(indices)

    docs_rows: List[Dict[str, Any]] = []
    cand_rows: List[Dict[str, Any]] = []
    view_rows: List[Dict[str, Any]] = []
    covered_gold = 0
    total_gold = 0
    skipped_no_control = 0

    print("[3/5] building documents/candidates ...")
    for idx in indices:
        if len(docs_rows) >= args.n_docs:
            break
        rec = toxicn[idx]
        content = rec.get("content", "")
        topic = rec.get("topic", "na") or "na"
        if topic_filter and topic not in topic_filter:
            continue
        gold_spans = state_gold.get(content) or state_gold_stripped.get(content.strip()) or []
        if args.include_gold and not gold_spans:
            continue
        if content not in concept_scores:
            continue
        vector = concept_scores[content]
        if len(vector) < len(concepts):
            continue
        concepts_k = top_concepts(vector, concepts, args.max_concepts)
        if not concepts_k or max(c["m3"] for c in concepts_k) <= 0.0:
            continue

        # candidate pool
        raw: List[Tuple[int, int, str]] = []
        raw.extend(lexicon_candidates(content, lexicon_words, max_n=4))
        raw.extend(clause_candidates(content, max_n=4))
        raw.extend(random_candidates(content, 1, gold_spans, rng))
        if args.include_gold:
            raw.extend(gold_candidates(gold_spans, max_n=args.gold_candidates))
        cands = dedupe_candidates(raw)
        # Keep gold/lexicon candidates first, then fill with random null spans.
        cands.sort(key=lambda x: (-source_priority(x[2]), x[0], x[1]))
        cands = cands[: args.max_candidates]
        if len(cands) < args.max_candidates:
            existing = [(c[0], c[1]) for c in cands]
            extra = random_candidates(
                content,
                args.max_candidates - len(cands),
                list(gold_spans) + existing,
                rng,
            )
            cands = dedupe_candidates(cands + extra)
            cands.sort(key=lambda x: (-source_priority(x[2]), x[0], x[1]))
            cands = cands[: args.max_candidates]
        cands.sort(key=lambda x: (x[0], x[1]))
        if len(cands) < args.min_candidates:
            continue

        # attach gold labels, control spans, donors
        doc_id = len(docs_rows)
        candidates = []
        for span_id, (start, end, source) in enumerate(cands[: args.max_candidates]):
            span = (start, end)
            is_gold = is_gold_candidate(span, gold_spans) if gold_spans else False
            if source == "gold":
                is_gold = True
            control = find_control_span(content, span, gold_spans, rng)
            if control is None:
                skipped_no_control += 1
                continue
            donors = sample_donors(donor_pool, topic, end - start, rng)
            if len(donors) != 2 or donors[0] == donors[1]:
                donors = [fallback_donor(end - start, rng), fallback_donor(end - start, rng)]
            candidates.append(
                {
                    "span_id": len(candidates),
                    "start": start,
                    "end": end,
                    "text": span_text(content, span),
                    "source": source,
                    "gold": bool(is_gold),
                    "control": {"start": control[0], "end": control[1], "text": span_text(content, control)},
                    "donors": donors,
                }
            )
        if len(candidates) < args.min_candidates:
            continue

        # gold recall for this doc
        for g in gold_spans:
            total_gold += 1
            if any(overlaps(g, (c["start"], c["end"])) for c in candidates):
                covered_gold += 1

        docs_rows.append(
            {
                "doc_id": doc_id,
                "content": content,
                "topic": topic,
                "toxic": rec.get("toxic", None),
                "gold_spans": [[int(s), int(e)] for s, e in gold_spans],
                "top_concepts": concepts_k,
                "n_candidates": len(candidates),
            }
        )

        for concept in concepts_k:
            for cand in candidates:
                cand_rows.append(
                    {
                        "doc_id": doc_id,
                        "cid": concept["cid"],
                        "chinese": concept["chinese"],
                        "m3_orig": concept["m3"],
                        "span_id": cand["span_id"],
                        "start": cand["start"],
                        "end": cand["end"],
                        "span_text": cand["text"],
                        "source": cand["source"],
                        "gold": cand["gold"],
                        "control": cand["control"],
                        "donors": cand["donors"],
                    }
                )
                span = (cand["start"], cand["end"])
                ctrl = (cand["control"]["start"], cand["control"]["end"])
                for variant, target, donor in (
                    ("s_d1", span, cand["donors"][0]),
                    ("s_d2", span, cand["donors"][1]),
                    ("c_d1", ctrl, cand["donors"][0]),
                    ("c_d2", ctrl, cand["donors"][1]),
                ):
                    view_rows.append(
                        {
                            "view_id": f"{doc_id}|{concept['cid']}|{cand['span_id']}|{variant}",
                            "doc_id": doc_id,
                            "cid": concept["cid"],
                            "chinese": concept["chinese"],
                            "span_id": cand["span_id"],
                            "variant": variant,
                            "content": replace_span(content, target, donor),
                        }
                    )

    print("[4/5] writing ...")
    write_jsonl(out_dir / "docs.jsonl", docs_rows)
    write_jsonl(out_dir / "candidates.jsonl", cand_rows)
    write_jsonl(out_dir / "views.jsonl", view_rows)

    recall = covered_gold / total_gold if total_gold else 0.0
    avg_cands = sum(d["n_candidates"] for d in docs_rows) / len(docs_rows) if docs_rows else 0.0
    print("[5/5] done")
    print(f"  docs={len(docs_rows)}  pairs={len(cand_rows)}  views={len(view_rows)}")
    print(f"  gold_span_recall={recall:.3f} ({covered_gold}/{total_gold})  avg_candidates={avg_cands:.1f}")
    print(f"  skipped_without_control={skipped_no_control}")
    print(f"  output_dir={out_dir}")
    if total_gold and recall < 0.5:
        print("  [warn] gold recall < 0.5: improve candidate generation before the main run.")


if __name__ == "__main__":
    main()
