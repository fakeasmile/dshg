r"""Generate counterfactual sentences with GLM-4-9B.

LLM script: the user runs it.  Input is `data/llm_counterfactual/prompts.jsonl`;
output is one generated sentence per prompt.  A PLM filter should be applied
after generation before using the pairs in training.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, default=Path("data/llm_counterfactual/prompts.jsonl"))
    p.add_argument("--out", type=Path, default=Path("results/llm_counterfactual/generated.jsonl"))
    p.add_argument("--base_model", type=Path, default=Path("/root/autodl-tmp/Qwen3-4B-Instruct-2507"))
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_input_length", type=int, default=512)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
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


def build_prompt(tokenizer, instruction: str) -> str:
    messages = [
        {"role": "system", "content": "你是一个中文改写助手。只输出改写后的句子，不要解释。"},
        {"role": "user", "content": instruction},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001
        return "\n".join([f"<|{m['role']}|>\n{m['content']}" for m in messages] + ["<|assistant|>\n"])


def clean(raw: str) -> str:
    text = (raw or "").strip()
    text = re.split(r"[\n\r]", text)[0].strip()
    text = re.sub(r"^(改写|输出|句子)[:：]\s*", "", text)
    return text.strip("\"'“”")


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.prompts)
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if args.resume and args.out.exists():
        for r in read_jsonl(args.out):
            done.add((r.get("id"), r.get("type")))
    rows = [r for r in rows if (r.get("id"), r.get("type")) not in done]
    print(f"pending={len(rows)}")
    if not rows:
        return
    if args.dry_run:
        print("dry run: not loading model")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(args.base_model), trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    device = next(model.parameters()).device

    random.seed(2026)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    append = args.resume and args.out.exists()
    pbar = tqdm(range(0, len(rows), args.batch_size), desc="generate", leave=False, mininterval=10.0)
    for start in pbar:
        chunk = rows[start: start + args.batch_size]
        prompts = [build_prompt(tokenizer, r["prompt"]) for r in chunk]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
        ).to(device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=1.05,
            )
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        raws = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        with open(args.out, "a" if append else "w", encoding="utf-8") as f:
            for r, raw in zip(chunk, raws):
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "text": r["text"],
                            "target": r.get("target"),
                            "argument": r.get("argument"),
                            "type": r["type"],
                            "generated": clean(raw),
                            "raw": raw.strip(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        append = True
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
