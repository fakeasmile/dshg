# -*- coding: utf-8 -*-
"""Pilot: can an LLM compile an aspect definition into executable checks?

No human labels are used. The model sees only the aspect name and 8 unlabeled
review excerpts, then writes 3 operational definitions per aspect and compiles
each into 3-5 executable checks.

Run (on the GPU box):
  python scripts/def_compile_pilot.py --model <Qwen3-4B path> --out results/def_pilot/definitions.json
"""
import argparse
import json
import os
import re
import sys

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ASPECTS = ["food", "ambiance", "service", "noise"]

PROMPT = """You are a careful linguist and annotation-scheme designer.
We are building an interpretable classifier for restaurant reviews. The target aspect is "{aspect}".
Below are 8 review excerpts. They are unlabeled: do NOT infer labels from them; use them only to see the style of the texts.

{reviews}

Task:
1. Propose 3 distinct, operational definitions of what it means for the "{aspect}" aspect to be Positive vs Negative in a review.
2. For each definition, compile it into 3-5 executable checks.
Each check must:
- be answerable by reading the review: a yes/no question, or a span to extract;
- be atomic (exactly one property);
- explicitly state how it handles negation ("not good"), quotation/report ("he said it was good"), conditionals ("if the food were better"), and comparison ("better than expected");
- require evidence (a quote or span from the review).

Return strict JSON only, with this shape:
{{"aspect": "{aspect}", "definitions": [{{"definition": "...", "checks": [{{"name": "...", "question": "...", "type": "presence|polarity|scope|comparison|condition", "negation_rule": "...", "quotation_rule": "...", "conditional_rule": "...", "evidence": "span"}}]}}]}}
Do not output any text outside the JSON."""


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    i, j = text.find("{"), text.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(text[i:j + 1])
        except json.JSONDecodeError:
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", default="data/def_pilot/reviews.json")
    ap.add_argument("--out", default="results/def_pilot/definitions.json")
    ap.add_argument("--max_new_tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    reviews = json.load(open(args.input, encoding="utf-8"))
    review_block = "\n".join(f"{i + 1}. {r['text']}" for i, r in enumerate(reviews))

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    out = {"model": args.model, "input": args.input, "aspects": {}}
    for aspect in tqdm(ASPECTS, leave=False, mininterval=30.0, desc="aspects"):
        messages = [{"role": "user", "content": PROMPT.format(aspect=aspect, reviews=review_block)}]
        try:
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 do_sample=True, temperature=args.temperature, top_p=args.top_p,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = parse_json(text)
        out["aspects"][aspect] = parsed if parsed is not None else {"raw": text}
        print(f"[{aspect}] parsed={parsed is not None} chars={len(text)}")
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("saved", args.out)


if __name__ == "__main__":
    sys.exit(main())
