r"""Score variant texts with GLM-4-9B-Chat via vLLM (direction 1).

Run from the repo root on the 32G AutoDL box (no path arguments needed):
    python scripts/score_vllm.py

The prompt, verbalizer and model-loading settings are copied from
D:\fscbm\scripts\generate_concept_vectors.py so that m3 is comparable.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ADJ_CSV,
    LLM_MODEL_PATH,
    PILOT_DIR,
    build_chat_messages,
    load_concepts,
    read_jsonl,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score variant texts with vLLM")
    p.add_argument("--views", type=Path, default=PILOT_DIR / "views.jsonl")
    p.add_argument("--out", type=Path, default=PILOT_DIR / "scores.jsonl")
    p.add_argument("--model_path", type=Path, default=LLM_MODEL_PATH)
    p.add_argument("--concepts_csv", type=Path, default=ADJ_CSV)
    p.add_argument("--limit", type=int, default=0, help="0 = all pending views")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_model_len", type=int, default=1024)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--check", action="store_true", help="check model/views/concepts/env, do not load the model")
    return p.parse_args()


def preflight(args: argparse.Namespace, n_views: int, n_concepts: int) -> List[str]:
    """Return a list of missing prerequisites; print a readable report."""
    missing: List[str] = []
    print("=== LLM scoring prerequisites ===")
    print(f"views:        {args.views}  ({n_views} rows)")
    if not args.views.exists():
        missing.append("views.jsonl missing")
    print(f"concepts_csv: {args.concepts_csv}  ({n_concepts} concepts)")
    if not args.concepts_csv.exists():
        missing.append("concepts CSV missing")
    print(f"model_path:   {args.model_path}")
    if not args.model_path.exists():
        missing.append("model directory missing")
    else:
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "tokenizer.model", "vocab.txt"):
            path = args.model_path / name
            print(f"  {name:20s} {'OK' if path.exists() else 'missing'}")
        weights = list(args.model_path.glob("*.safetensors")) + list(args.model_path.glob("pytorch_model*.bin"))
        print(f"  weights             {len(weights)} file(s)")
        if not weights:
            missing.append("model weights missing")
        if not (args.model_path / "config.json").exists():
            missing.append("config.json missing")
    try:
        import torch

        print(f"torch:        {torch.__version__}  cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"gpu:          {torch.cuda.get_device_name(0)}  mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    except Exception as exc:  # noqa: BLE001
        print(f"torch:        MISSING ({exc})")
        missing.append("torch missing")
    try:
        import transformers

        print(f"transformers: {transformers.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"transformers: MISSING ({exc})")
        missing.append("transformers missing")
    try:
        import vllm

        print(f"vllm:         {getattr(vllm, '__version__', 'unknown')}")
    except Exception as exc:  # noqa: BLE001
        print(f"vllm:         MISSING ({exc})")
        missing.append("vllm missing")
    if missing:
        print("MISSING: " + "; ".join(missing))
    else:
        print("READY")
    return missing


def get_first_token_ids(words: List[str], tokenizer) -> List[int]:
    ids: List[int] = []
    for word in words:
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if encoded:
            ids.append(encoded[0])
    # dedupe preserving order
    return list(dict.fromkeys(ids))


def extract_level_probs(first_token_logprobs, level_ids: List[int]) -> List[float]:
    if not first_token_logprobs:
        return [0.0, 0.0, 0.0]
    probs = {tid: math.exp(obj.logprob) for tid, obj in first_token_logprobs.items()}
    return [float(probs.get(tid, 0.0)) for tid in level_ids]


def main() -> None:
    args = parse_args()
    if not args.views.exists():
        raise FileNotFoundError(args.views)

    views: List[Dict[str, Any]] = read_jsonl(args.views)
    concepts = load_concepts(args.concepts_csv)
    definitions = {c["chinese"]: c["definition"] for c in concepts}
    if args.check:
        missing = preflight(args, len(views), len(concepts))
        sys.exit(1 if missing else 0)

    done = set()
    if args.resume and args.out.exists():
        for rec in read_jsonl(args.out):
            done.add(rec.get("view_id"))
    pending = [v for v in views if v.get("view_id") not in done]
    if args.limit and args.limit > 0:
        pending = pending[: args.limit]

    print(f"views={len(views)}  done={len(done)}  pending={len(pending)}")
    if not pending:
        print("nothing to do")
        return
    n_batches = (len(pending) + args.batch_size - 1) // args.batch_size
    print(f"batches={n_batches}  batch_size={args.batch_size}")
    if args.dry_run:
        print("dry run: not loading vLLM")
        return

    if not args.model_path.exists():
        raise FileNotFoundError(
            f"model path not found: {args.model_path}. "
            "Pass --model_path to the GLM-4-9B-Chat directory."
        )

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path), trust_remote_code=True, padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    level_ids = get_first_token_ids(["1", "2", "3"], tokenizer)
    if len(level_ids) != 3:
        raise RuntimeError(f"could not find three level token ids: {level_ids}")
    print(f"level token ids: {level_ids}")

    print("loading vLLM model ...")
    llm = LLM(
        model=str(args.model_path),
        trust_remote_code=True,
        dtype="auto",
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
    )
    sampling_params = SamplingParams(max_tokens=1, temperature=0, logprobs=20)

    append = args.resume and args.out.exists()
    if args.out.exists() and not append:
        args.out.unlink()

    for batch_idx in range(n_batches):
        chunk = pending[batch_idx * args.batch_size: (batch_idx + 1) * args.batch_size]
        prompts = []
        for view in chunk:
            chinese = view["chinese"]
            messages = build_chat_messages(view["content"], chinese, definitions.get(chinese))
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompt += "\n"
            prompts.append(prompt)

        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        if len(outputs) != len(chunk):
            raise RuntimeError(f"batch output mismatch: {len(outputs)} vs {len(chunk)}")

        rows = []
        for view, out in zip(chunk, outputs):
            try:
                first = out.outputs[0].logprobs
                first = first[0] if first else None
                p1, p2, p3 = extract_level_probs(first, level_ids)
            except Exception:  # noqa: BLE001
                p1 = p2 = p3 = 0.0
            total = p1 + p2 + p3
            m3 = p3 / (total + 1e-8)
            rows.append(
                {
                    "view_id": view["view_id"],
                    "doc_id": view["doc_id"],
                    "cid": view["cid"],
                    "span_id": view["span_id"],
                    "variant": view["variant"],
                    "p1": p1,
                    "p2": p2,
                    "p3": p3,
                    "m3": m3,
                }
            )
        write_jsonl(args.out, rows, append=append)
        append = True
        print(f"  batch {batch_idx + 1}/{n_batches} written ({len(rows)} rows)")

    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
