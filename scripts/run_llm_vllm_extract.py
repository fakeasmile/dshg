r"""Zero-shot structured extraction with vLLM (Qwen3-4B / GLM-4-9B).

Fallback when LoRA weights are not available.  The user runs it on AutoDL.
For best quality, use the LoRA extractor instead.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model_path", type=Path, default=Path("/root/autodl-tmp/Qwen3-4B-Instruct-2507"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_tokens", type=int, default=128)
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


def build_prompt(tokenizer, text: str) -> str:
    messages = [
        {"role": "system", "content": "你是中文仇恨言论标注助手。只输出一行JSON，不要解释。"},
        {
            "role": "user",
            "content": (
                "从下面中文文本中抽取仇恨言论四元组。\n"
                "要求：\n"
                "1. target 和 argument 必须是原文中的连续片段；没有就写 null。\n"
                "2. group 只能是 Region、Race、Gender、LGBT、non-hate 之一。\n"
                "3. hateful 只能是 hate 或 non-hate。\n"
                "4. 一段文本可能有多个四元组，全部列出。\n"
                "只输出JSON：{\"targets\":[{\"target\":\"...\",\"argument\":\"...\",\"group\":\"...\",\"hateful\":\"...\"}]}\n"
                f"文本：{text}"
            ),
        },
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001
        return "\n".join([f"<|{m['role']}|>\n{m['content']}" for m in messages] + ["<|assistant|>\n"])


def parse_json(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    for candidate in [text]:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "targets" in obj:
                return obj
        except Exception:  # noqa: BLE001
            pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "targets" in obj:
                return obj
        except Exception:  # noqa: BLE001
            pass
    return None


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if args.resume and args.out.exists():
        for r in read_jsonl(args.out):
            done.add(r.get("id"))
    rows = [r for r in rows if r.get("id") not in done]
    print(f"pending={len(rows)}")
    if not rows:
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
    llm = LLM(
        model=str(args.model_path),
        trust_remote_code=True,
        dtype="auto",
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        max_model_len=1024,
        max_num_seqs=32,
        max_num_batched_tokens=16384,
    )
    sampling = SamplingParams(max_tokens=args.max_tokens, temperature=0, stop=["\n"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    append = args.resume and args.out.exists()
    pbar = tqdm(range(0, len(rows), args.batch_size), desc="extract", leave=False, mininterval=10.0)
    for start in pbar:
        chunk = rows[start: start + args.batch_size]
        prompts = [build_prompt(tokenizer, r["text"]) for r in chunk]
        outs = llm.generate(prompts, sampling, use_tqdm=False)
        with open(args.out, "a" if append else "w", encoding="utf-8") as f:
            for r, out in zip(chunk, outs):
                raw = out.outputs[0].text if out.outputs else ""
                pred = parse_json(raw)
                f.write(
                    json.dumps(
                        {"id": r["id"], "text": r["text"], "raw": raw.strip(), "pred": pred, "parse_ok": pred is not None},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        append = True
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
