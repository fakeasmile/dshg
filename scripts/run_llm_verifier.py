r"""LLM verifier for low-confidence X-CBM samples.

Input: {"id", "text", "p_plm", "label"}
Output: {"id", "text", "p_plm", "label", "pred", "raw"}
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
    p.add_argument("--model_path", type=Path, default=Path("/root/autodl-tmp/Qwen3-4B"))
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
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
        {"role": "system", "content": "你是中文内容审核员。只输出 hate 或 non-hate。"},
        {"role": "user", "content": f"判断下面中文文本是否是仇恨言论（针对性别、种族、地域、LGBTQ 群体的攻击、侮辱、贬低、威胁或煽动歧视）。只输出 hate 或 non-hate，不要解释。\n文本：{text}"},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001
        return "\n".join([f"<|{m['role']}|>\n{m['content']}" for m in messages] + ["<|assistant|>\n"])


def parse(raw: str) -> Optional[int]:
    s = (raw or "").strip().lower()
    if "non-hate" in s or "non hate" in s or "不仇恨" in s or "正常" in s:
        return 0
    if "hate" in s or "仇恨" in s:
        return 1
    return None


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[: args.limit]
    print(f"rows={len(rows)}")
    if args.dry_run:
        print("dry run: not loading model")
        return
    if not args.model_path.exists():
        raise FileNotFoundError(f"model path not found: {args.model_path}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path), trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    device = next(model.parameters()).device

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for start in tqdm(range(0, len(rows), args.batch_size), desc="verify", leave=False, mininterval=10.0):
            chunk = rows[start: start + args.batch_size]
            prompts = [build_prompt(tokenizer, r["text"]) for r in chunk]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
            raws = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, raw in zip(chunk, raws):
                f.write(
                    json.dumps(
                        {"id": r["id"], "text": r["text"], "p_plm": r["p_plm"], "label": r["label"], "pred": parse(raw), "raw": raw.strip()},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
