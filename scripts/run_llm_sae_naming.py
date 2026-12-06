"""MIS-CBM Step 2b: name SAE features with GLM-4-9B via vLLM.

LLM script: the user runs it. One prompt per feature; short output.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model_path", type=Path, default=Path("/root/autodl-tmp/glm-4-9b-chat"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_tokens", type=int, default=24)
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
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_name(raw: str) -> Optional[str]:
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            name = obj.get("name") or obj.get("concept")
            if name:
                return str(name).strip().strip("\"'“”")
        except Exception:  # noqa: BLE001
            pass
    line = text.splitlines()[0].strip()
    line = line.strip("\"'“”")
    line = re.sub(r"^(概念|名称|答案)[:：]\s*", "", line)
    return line or None


def main() -> None:
    args = parse_args()
    prompts = read_jsonl(args.prompts)
    if args.limit and args.limit > 0:
        prompts = prompts[: args.limit]

    done = set()
    if args.resume and args.out.exists():
        for rec in read_jsonl(args.out):
            done.add(rec.get("feature_id"))
    pending = [p for p in prompts if p.get("feature_id") not in done]
    print(f"prompts={len(prompts)} done={len(done)} pending={len(pending)}")
    if not pending:
        return
    if args.dry_run:
        print("dry run: not loading vLLM")
        return
    if not args.model_path.exists():
        raise FileNotFoundError(f"model path not found: {args.model_path}")

    from transformers import AutoTokenizer
    from tqdm import tqdm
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
        max_model_len=1024,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
    )
    sampling = SamplingParams(max_tokens=args.max_tokens, temperature=0, stop=["\n"])

    batches = math.ceil(len(pending) / args.batch_size)
    append = args.resume and args.out.exists()
    pbar = tqdm(range(batches), desc="name", unit="batch", leave=False, mininterval=1.0)
    for bi in pbar:
        chunk = pending[bi * args.batch_size: (bi + 1) * args.batch_size]
        chats = []
        for rec in chunk:
            messages = [
                {"role": "system", "content": "只输出一个短语，不要解释。"},
                {"role": "user", "content": rec["prompt"]},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            chats.append(text + "\n")
        outs = llm.generate(chats, sampling, use_tqdm=False)
        if len(outs) != len(chunk):
            raise RuntimeError(f"output mismatch: {len(outs)} vs {len(chunk)}")
        rows = []
        for rec, out in zip(chunk, outs):
            raw = out.outputs[0].text if out.outputs else ""
            name = parse_name(raw)
            rows.append(
                {
                    "feature_id": rec["feature_id"],
                    "name": name,
                    "raw": raw.strip(),
                    "parse_ok": name is not None,
                }
            )
        write_jsonl(args.out, rows, append=append)
        append = True
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
