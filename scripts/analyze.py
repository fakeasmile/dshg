"""Compute mirror statistics, FDR selection and pilot metrics (direction 1).

Usage:
    python scripts\analyze.py \
        --docs results\pilot\docs.jsonl \
        --candidates results\pilot\candidates.jsonl \
        --scores results\pilot\scores.jsonl \
        --out_dir results\pilot --q 0.1

The main quantities:
    Δ_s(d) = logit(m3(x)) - logit(m3(x with s -> donor d))
    D(d)   = Δ_s(d) - Δ_control(d)
    M      = |D(d1)+D(d2)| - |D(d1)-D(d2)|
    FDP(t) = (1 + #{M <= -t}) / max(1, #{M >= t})
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CONCEPT_JSON,
    auroc,
    clipped_logit,
    cohen_d,
    load_concept_scores,
    load_concepts,
    mean,
    percentile,
    read_jsonl,
    sd,
    skew,
    source_priority,
)

RowKey = Tuple[int, int, int]  # doc_id, cid, span_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze FDR concept-span pilot")
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--concept_json", type=Path, default=CONCEPT_JSON)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--q", type=float, default=0.1)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--min_pairs", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--statistic",
        choices=["mirror", "signed"],
        default="mirror",
        help="mirror: |D1+D2|-|D1-D2| (CORAL); signed: (D1+D2)/2 (one-sided)",
    )
    return p.parse_args()


def key_of(row: Dict[str, Any]) -> RowKey:
    return (int(row["doc_id"]), int(row["cid"]), int(row["span_id"]))


def parse_scores(rows: Iterable[Dict[str, Any]]) -> Dict[Tuple[int, int, int, str], float]:
    out: Dict[Tuple[int, int, int, str], float] = {}
    for r in rows:
        k = (int(r["doc_id"]), int(r["cid"]), int(r["span_id"]), str(r["variant"]))
        out[k] = float(r["m3"])
    return out


def build_table(
    docs: Dict[int, Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    scores: Dict[Tuple[int, int, int, str], float],
    orig: Dict[str, List[float]],
) -> Tuple[List[Dict[str, Any]], int]:
    table: List[Dict[str, Any]] = []
    skipped = 0
    for row in candidates:
        doc_id = int(row["doc_id"])
        cid = int(row["cid"])
        span_id = int(row["span_id"])
        doc = docs.get(doc_id)
        if doc is None:
            skipped += 1
            continue
        content = doc["content"]
        vec = orig.get(content)
        if vec is None or cid >= len(vec):
            skipped += 1
            continue
        m3 = {
            "orig": float(vec[cid]),
            "s_d1": scores.get((doc_id, cid, span_id, "s_d1")),
            "s_d2": scores.get((doc_id, cid, span_id, "s_d2")),
            "c_d1": scores.get((doc_id, cid, span_id, "c_d1")),
            "c_d2": scores.get((doc_id, cid, span_id, "c_d2")),
        }
        if any(v is None for v in m3.values()):
            skipped += 1
            continue
        l0 = clipped_logit(m3["orig"])
        ds = [l0 - clipped_logit(m3["s_d1"]), l0 - clipped_logit(m3["s_d2"])]
        dc = [l0 - clipped_logit(m3["c_d1"]), l0 - clipped_logit(m3["c_d2"])]
        d = [ds[0] - dc[0], ds[1] - dc[1]]
        mirror = abs(d[0] + d[1]) - abs(d[0] - d[1])
        table.append(
            {
                "doc_id": doc_id,
                "cid": cid,
                "chinese": row["chinese"],
                "span_id": span_id,
                "start": int(row["start"]),
                "end": int(row["end"]),
                "span_text": row["span_text"],
                "source": row["source"],
                "gold": bool(row["gold"]),
                "m3_orig": m3["orig"],
                "m3_s_d1": m3["s_d1"],
                "m3_s_d2": m3["s_d2"],
                "m3_c_d1": m3["c_d1"],
                "m3_c_d2": m3["c_d2"],
                "D1": d[0],
                "D2": d[1],
                "M": mirror,
                "E": (d[0] + d[1]) / 2.0,
            }
        )
    return table, skipped


def select_fdr(rows: List[Dict[str, Any]], q: float, min_pairs: int, stat_key: str = "M") -> Tuple[Optional[float], Optional[float], Set[RowKey]]:
    if len(rows) < min_pairs:
        return None, None, set()
    ms = [float(r[stat_key]) for r in rows]
    # Gaussian-mirror / knockoff convention: take the smallest t whose
    # estimated FDP is <= q, i.e. the most inclusive set that still controls
    # FDR.  Taking the largest t would select fewer items as q grows.
    thresholds = sorted({m for m in ms if m > 0})
    for t in thresholds:
        n_ge = sum(1 for m in ms if m >= t)
        if n_ge == 0:
            continue
        n_le = sum(1 for m in ms if m <= -t)
        est = (1.0 + n_le) / n_ge
        if est <= q:
            selected = {key_of(r) for r in rows if float(r[stat_key]) >= t}
            return float(t), float(est), selected
    return None, None, set()


def per_doc_stats(rows: List[Dict[str, Any]], selected: Set[RowKey]) -> List[Dict[str, Any]]:
    by_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_doc[int(r["doc_id"])].append(r)
    stats = []
    for doc_id, rs in by_doc.items():
        sel = [r for r in rs if key_of(r) in selected]
        gold_spans = {(doc_id, int(r["span_id"])) for r in rs if r["gold"]}
        sel_gold = {(doc_id, int(r["span_id"])) for r in sel if r["gold"]}
        stats.append(
            {
                "doc_id": doc_id,
                "n_pairs": len(rs),
                "n_sel": len(sel),
                "n_false": sum(1 for r in sel if not r["gold"]),
                "n_sel_gold": len(sel_gold),
                "n_gold_spans": len(gold_spans),
                "gold_pairs": sum(1 for r in rs if r["gold"]),
                "sel_gold_pairs": sum(1 for r in sel if r["gold"]),
            }
        )
    return stats


def aggregate(stats: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n_sel = sum(s["n_sel"] for s in stats)
    n_false = sum(s["n_false"] for s in stats)
    n_gold = sum(s["n_gold_spans"] for s in stats)
    n_sel_gold = sum(s["n_sel_gold"] for s in stats)
    gold_pairs = sum(s["gold_pairs"] for s in stats)
    sel_gold_pairs = sum(s["sel_gold_pairs"] for s in stats)
    return {
        "n_docs": len(stats),
        "n_selected": n_sel,
        "n_false": n_false,
        "fdr": (n_false / n_sel) if n_sel else 0.0,
        "n_gold_spans": n_gold,
        "n_selected_gold_spans": n_sel_gold,
        "power_span": (n_sel_gold / n_gold) if n_gold else 0.0,
        "pair_power": (sel_gold_pairs / gold_pairs) if gold_pairs else 0.0,
        "mean_set_size": mean([s["n_sel"] for s in stats]) if stats else 0.0,
        "empty_docs": sum(1 for s in stats if s["n_sel"] == 0),
    }


def bootstrap_ci(stats: Sequence[Dict[str, Any]], n_boot: int, seed: int) -> Dict[str, List[float]]:
    import random

    if n_boot <= 0 or not stats:
        return {"fdr": [], "power_span": [], "mean_set_size": []}
    rng = random.Random(seed)
    fdr_vals, power_vals, size_vals = [], [], []
    for _ in range(n_boot):
        sample = [rng.choice(stats) for _ in stats]
        agg = aggregate(sample)
        fdr_vals.append(agg["fdr"])
        power_vals.append(agg["power_span"])
        size_vals.append(agg["mean_set_size"])
    return {
        "fdr": [percentile(fdr_vals, 2.5), percentile(fdr_vals, 97.5)],
        "power_span": [percentile(power_vals, 2.5), percentile(power_vals, 97.5)],
        "mean_set_size": [percentile(size_vals, 2.5), percentile(size_vals, 97.5)],
    }


def diagnostics(rows: List[Dict[str, Any]], stat_key: str = "M") -> Dict[str, Any]:
    null_m = [float(r[stat_key]) for r in rows if not r["gold"]]
    gold_m = [float(r[stat_key]) for r in rows if r["gold"]]
    return {
        "statistic": stat_key,
        "null_mean": mean(null_m),
        "null_sd": sd(null_m),
        "null_skew": skew(null_m),
        "frac_null_positive": (sum(1 for m in null_m if m > 0) / len(null_m)) if null_m else 0.0,
        "gold_mean": mean(gold_m),
        "gold_sd": sd(gold_m),
        "auroc_pair": auroc([float(r[stat_key]) for r in rows], [1 if r["gold"] else 0 for r in rows]),
    }


def select_baseline_topn(rows: List[Dict[str, Any]], method_stats: Sequence[Dict[str, Any]]) -> Set[RowKey]:
    """Per doc: select the same number of pairs as the method, ranked by concept score then source prior."""
    by_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_doc[int(r["doc_id"])].append(r)
    n_by_doc = {int(s["doc_id"]): int(s["n_sel"]) for s in method_stats}
    selected: Set[RowKey] = set()
    for doc_id, rs in by_doc.items():
        n = n_by_doc.get(doc_id, 0)
        if n <= 0:
            continue
        ranked = sorted(
            rs,
            key=lambda r: (
                -float(r["m3_orig"]),
                -source_priority(str(r["source"]), baseline=True),
                int(r["start"]),
                int(r["span_id"]),
            ),
        )
        for r in ranked[:n]:
            selected.add(key_of(r))
    return selected


def select_baseline_random(rows: List[Dict[str, Any]], method_stats: Sequence[Dict[str, Any]], seed: int) -> Set[RowKey]:
    import random

    rng = random.Random(seed)
    by_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_doc[int(r["doc_id"])].append(r)
    n_by_doc = {int(s["doc_id"]): int(s["n_sel"]) for s in method_stats}
    selected: Set[RowKey] = set()
    for doc_id, rs in by_doc.items():
        n = min(n_by_doc.get(doc_id, 0), len(rs))
        for r in rng.sample(rs, n) if n else []:
            selected.add(key_of(r))
    return selected


def deletion_effect(rows: List[Dict[str, Any]], selected: Set[RowKey], seed: int) -> Dict[str, Any]:
    import random

    rng = random.Random(seed + 1)
    sel = [r for r in rows if key_of(r) in selected]
    unsel = [r for r in rows if key_of(r) not in selected]
    if not sel or not unsel:
        return {"n_selected": len(sel), "n_unselected": len(unsel)}
    sel_effect = [(float(r["D1"]) + float(r["D2"])) / 2.0 for r in sel]
    unsel_effect = [(float(r["D1"]) + float(r["D2"])) / 2.0 for r in unsel]
    random_effect = [(float(r["D1"]) + float(r["D2"])) / 2.0 for r in rng.sample(unsel, min(len(sel), len(unsel)))]
    return {
        "n_selected": len(sel),
        "n_unselected": len(unsel),
        "mean_selected": mean(sel_effect),
        "mean_unselected": mean(unsel_effect),
        "mean_random_unselected": mean(random_effect),
        "cohen_d_vs_unselected": cohen_d(sel_effect, unsel_effect),
        "cohen_d_vs_random": cohen_d(sel_effect, random_effect),
    }


def write_table(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "doc_id", "cid", "chinese", "span_id", "start", "end", "span_text", "source", "gold",
        "m3_orig", "m3_s_d1", "m3_s_d2", "m3_c_d1", "m3_c_d2", "D1", "D2", "M", "E",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fields})


def save_selections(path: Path, rows: List[Dict[str, Any]], selected: Set[RowKey], t: Optional[float], est: Optional[float]) -> None:
    by_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_doc[int(r["doc_id"])].append(r)
    out = []
    for doc_id, rs in sorted(by_doc.items()):
        chosen = [
            {"cid": int(r["cid"]), "span_id": int(r["span_id"]), "span_text": r["span_text"], "M": float(r["M"]), "E": float(r["E"]), "gold": bool(r["gold"])}
            for r in rs if key_of(r) in selected
        ]
        out.append({"doc_id": doc_id, "threshold": t, "fdp_est": est, "selected": chosen})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    docs_list = read_jsonl(args.docs)
    docs = {int(d["doc_id"]): d for d in docs_list}
    candidates = read_jsonl(args.candidates)
    scores = parse_scores(read_jsonl(args.scores))
    concepts = load_concepts()
    orig, dups = load_concept_scores(args.concept_json)
    print(f"docs={len(docs)} candidates={len(candidates)} scores={len(scores)} orig={len(orig)}")

    rows, skipped = build_table(docs, candidates, scores, orig)
    print(f"table_rows={len(rows)} skipped_missing_variants={skipped}")
    if not rows:
        raise SystemExit("no complete rows; check scores paths/variants")

    write_table(args.out_dir / "table.csv", rows)

    # Candidate recall (gold spans covered by any candidate of the doc)
    docs_with_gold = 0
    gold_total = 0
    gold_covered = 0
    by_doc_rows: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_doc_rows[int(r["doc_id"])].append(r)
    for doc_id, rs in by_doc_rows.items():
        doc = docs.get(doc_id)
        if not doc or not doc.get("gold_spans"):
            continue
        docs_with_gold += 1
        gold = [tuple(x) for x in doc["gold_spans"]]
        for g in gold:
            gold_total += 1
            if any(not (g[1] <= r["start"] or r["end"] <= g[0]) for r in rs):
                gold_covered += 1
    candidate_recall = (gold_covered / gold_total) if gold_total else 0.0
    stat_key = "M" if args.statistic == "mirror" else "E"

    # Method: per-document and pooled thresholds
    per_doc_sel: Dict[int, Set[RowKey]] = {}
    per_doc_info = {}
    for doc_id, rs in by_doc_rows.items():
        t, est, sel = select_fdr(rs, args.q, args.min_pairs, stat_key)
        per_doc_sel[doc_id] = sel
        per_doc_info[doc_id] = {"threshold": t, "fdp_est": est, "n": len(sel)}
    method_selected = set().union(*per_doc_sel.values()) if per_doc_sel else set()
    method_stats = per_doc_stats(rows, method_selected)
    method_metrics = aggregate(method_stats)
    method_metrics["auroc_pair"] = auroc([float(r[stat_key]) for r in rows], [1 if r["gold"] else 0 for r in rows])
    method_metrics["mean_threshold"] = mean([v["threshold"] for v in per_doc_info.values() if v["threshold"] is not None])
    method_metrics["ci"] = bootstrap_ci(method_stats, args.bootstrap, args.seed)

    pooled_t, pooled_est, pooled_selected = select_fdr(rows, args.q, args.min_pairs, stat_key)
    pooled_stats = per_doc_stats(rows, pooled_selected)
    pooled_metrics = aggregate(pooled_stats)
    pooled_metrics["auroc_pair"] = method_metrics["auroc_pair"]
    pooled_metrics["threshold"] = pooled_t
    pooled_metrics["fdp_est"] = pooled_est
    pooled_metrics["ci"] = bootstrap_ci(pooled_stats, args.bootstrap, args.seed)

    # Baselines at the method's per-doc set size
    topn_selected = select_baseline_topn(rows, method_stats)
    topn_metrics = aggregate(per_doc_stats(rows, topn_selected))
    topn_metrics["auroc_pair"] = method_metrics["auroc_pair"]
    topn_metrics["ci"] = bootstrap_ci(per_doc_stats(rows, topn_selected), args.bootstrap, args.seed)

    random_selected = select_baseline_random(rows, method_stats, args.seed + 2)
    random_metrics = aggregate(per_doc_stats(rows, random_selected))
    random_metrics["auroc_pair"] = method_metrics["auroc_pair"]

    oracle_selected = {key_of(r) for r in rows if r["gold"]}
    oracle_metrics = aggregate(per_doc_stats(rows, oracle_selected))

    all_selected = {key_of(r) for r in rows}
    all_metrics = aggregate(per_doc_stats(rows, all_selected))

    # Calibration over q
    calibration = []
    for q in (0.05, 0.1, 0.2):
        sel_doc: Dict[int, Set[RowKey]] = {}
        for doc_id, rs in by_doc_rows.items():
            _, _, sel = select_fdr(rs, q, args.min_pairs, stat_key)
            sel_doc[doc_id] = sel
        selected_q = set().union(*sel_doc.values()) if sel_doc else set()
        metrics_q = aggregate(per_doc_stats(rows, selected_q))
        calibration.append({"q": q, **metrics_q})

    diag = diagnostics(rows, stat_key)
    diag["candidate_recall"] = candidate_recall
    diag["docs_with_gold"] = docs_with_gold
    diag["concept_dups"] = dups
    if diag["null_sd"] and abs(diag["null_mean"]) > 0.2 * diag["null_sd"]:
        print(f"[warn] null {stat_key} mean is far from 0 (>0.2 sd): donor/control symmetry may be violated")

    deletion = deletion_effect(rows, method_selected, args.seed)

    summary = {
        "config": {
            "q": args.q,
            "bootstrap": args.bootstrap,
            "min_pairs": args.min_pairs,
            "statistic": args.statistic,
            "docs": len(docs),
            "table_rows": len(rows),
            "skipped_missing_variants": skipped,
        },
        "method": {"per_doc": method_metrics, "pooled": pooled_metrics},
        "calibration": calibration,
        "baselines": {
            "topn_score_source": topn_metrics,
            "random_same_size": random_metrics,
            "oracle_gold": oracle_metrics,
            "all_pairs": all_metrics,
        },
        "diagnostics": diag,
        "deletion": deletion,
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    save_selections(args.out_dir / "selections_per_doc.jsonl", rows, method_selected, None, None)
    with open(args.out_dir / "per_doc_thresholds.jsonl", "w", encoding="utf-8") as f:
        for doc_id, info in sorted(per_doc_info.items()):
            f.write(json.dumps({"doc_id": doc_id, **info}, ensure_ascii=False) + "\n")
    with open(args.out_dir / "selections_pooled.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"threshold": pooled_t, "fdp_est": pooled_est, "n_selected": len(pooled_selected)}, ensure_ascii=False) + "\n")

    print("\n=== method (per-doc FDR, q=%.2f) ===" % args.q)
    print(f"docs={method_metrics['n_docs']} selected={method_metrics['n_selected']} "
          f"FDR={method_metrics['fdr']:.3f} power={method_metrics['power_span']:.3f} "
          f"set_size={method_metrics['mean_set_size']:.2f} auroc={method_metrics['auroc_pair']}")
    if method_metrics["ci"].get("fdr"):
        print(f"  FDR 95% CI={method_metrics['ci']['fdr']}  power CI={method_metrics['ci']['power_span']}")
    print("\n=== baselines ===")
    for name, m in (
        ("topn_score_source", topn_metrics),
        ("random_same_size", random_metrics),
        ("oracle_gold", oracle_metrics),
        ("all_pairs", all_metrics),
    ):
        print(f"{name:20s} selected={m['n_selected']:5d} FDR={m['fdr']:.3f} power={m['power_span']:.3f}")
    print("\n=== diagnostics ===")
    print(f"candidate_recall={diag['candidate_recall']:.3f}  null_mean={diag['null_mean']:.3f} "
          f"null_sd={diag['null_sd']:.3f}  null_skew={diag['null_skew']:.3f}  gold_mean={diag['gold_mean']:.3f}")
    print("\n=== calibration ===")
    for c in calibration:
        print(f"q={c['q']:.2f}  FDR={c['fdr']:.3f}  power={c['power_span']:.3f}  selected={c['n_selected']}")
    print("\n=== deletion ===")
    print(json.dumps(deletion, ensure_ascii=False, indent=2))
    print(f"\noutputs: {args.out_dir}")


if __name__ == "__main__":
    main()
