"""Stage 0: zero-shot target/predicate extraction with GLM-4-9B via vLLM.

LLM script: the user runs it on AutoDL. The assistant only writes/reviews it.
Prompt is one direct instruction + one JSON output; no chain-of-thought.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model_path", type=Path, default=Path("/root/autodl-tmp/glm-4-9b-chat"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_tokens", type=int, default=100)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_span(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    s = value.strip().strip("\"'“”‘’")
    if not s or s.lower() in {"null", "none", "nan", "无", "没有", "未知"}:
        return None
    return s


def parse_extraction(raw: str) -> Tuple[Optional[str], Optional[str], bool]:
    """Return (target, predicate, parse_ok). Robust to fences and stray text."""
    text = (raw or "").strip()
    if not text:
        return None, None, False

    # strip code fences if present
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")
    candidate = text[start:end + 1] if start >= 0 and end > start else ""
    if candidate:
        try:
            obj = json.loads(candidate)
            target = clean_span(obj.get("target", obj.get("Target")))
            predicate = clean_span(obj.get("predicate", obj.get("Predicate")))
            return target, predicate, True
        except Exception:  # noqa: BLE001
            pass

    # regex fallback: only accept explicit key: value
    mt = re.search(r'"?target"?\s*[:：]\s*"([^"]*)"', text)
    mp = re.search(r'"?predicate"?\s*[:：]\s*"([^"]*)"', text)
    if mt or mp:
        return clean_span(mt.group(1) if mt else None), clean_span(mp.group(1) if mp else None), False

    return None, None, False


def main() -> None:
    args = parse_args()
    prompts = read_jsonl(args.prompts)
    if args.limit and args.limit > 0:
        prompts = prompts[: args.limit]

    done = set()
    if args.resume and args.out.exists():
        for rec in read_jsonl(args.out):
            done.add(rec.get("id"))
    pending = [p for p in prompts if p.get("id") not in done]

    print(f"prompts={len(prompts)} done={len(done)} pending={len(pending)}")
    if not pending:
        print("nothing to do")
        return
    batches = math.ceil(len(pending) / args.batch_size)
    print(f"batches={batches} batch_size={args.batch_size}")
    if args.dry_run:
        print("dry run: not loading vLLM")
        return

    if not args.model_path.exists():
        raise FileNotFoundError(f"model path not found: {args.model_path}")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = LLM(
        model=str(args.model_path),
        trust_remote_code=True,
        dtype="auto",
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        max_model_len=512,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
    )
    sampling = SamplingParams(max_tokens=args.max_tokens, temperature=0, stop=["\n\n"])

    append = args.resume and args.out.exists()
    if args.out.exists() and not append:
        args.out.unlink()

    system = "你是内容审核员。只输出 JSON，不要解释。"
    for bi in range(batches):
        chunk = pending[bi * args.batch_size: (bi + 1) * args.batch_size]
        chats = []
        for rec in chunk:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": rec["prompt"]},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            chats.append(prompt + "\n")

        outputs = llm.generate(chats, sampling, use_tqdm=False)
        if len(outputs) != len(chunk):
            raise RuntimeError(f"output mismatch: {len(outputs)} vs {len(chunk)}")

        rows = []
        for rec, out in zip(chunk, outputs):
            raw = out.outputs[0].text if out.outputs else ""
            target, predicate, ok = parse_extraction(raw)
            rows.append(
                {
                    "id": rec["id"],
                    "text": rec["text"],
                    "label": rec.get("label"),
                    "topic": rec.get("topic"),
                    "target": target,
                    "predicate": predicate,
                    "parse_ok": ok,
                    "raw": raw.strip(),
                }
            )
        write_jsonl(args.out, rows, append=append)
        append = True
        print(f"batch {bi + 1}/{batches} written")

    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
