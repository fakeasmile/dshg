# -*- coding: utf-8 -*-
"""Second pilot: compile a GIVEN definition into executable checks.

The definition is fixed (written by us, one sentence). The model's only job is
to operationalize it. Hard constraints forbid restating the definition, using
recommendation/overall rating, or generic scope boilerplate.

Run:
  python scripts/def_compile_given.py --model <Qwen3-4B path> --out results/def_pilot/compiled_given.json
"""
import argparse
import json
import os
import re
import sys

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = """You are a careful annotation-scheme designer. A fixed definition of an aspect is given below.
Your ONLY job is to compile this definition into executable checks. Do NOT invent a new definition. Do NOT restate the definition as a check.

Aspect: {aspect}
Definition: {definition}

Unlabeled review excerpts (for style only; do NOT infer labels from them):
{reviews}

Compile the definition into 4-5 executable checks. Hard constraints:
1. Each check is ONE observable property, answerable by reading a review with yes/no or a span.
2. NEVER use recommendation, return visit, overall rating, or "would go back" as a check: those predict the review label, not this aspect.
3. NEVER restate the definition (e.g., "is the food positive?" is forbidden).
4. Each check must include:
   - question: yes/no question or span-extraction request
   - evidence_type: "span" or "word" or "absence"
   - positive_cue: concrete words/phrases that satisfy it
   - negative_cue: concrete words/phrases that violate it
   - negation_rule: how "not X" changes THIS check (not a generic polarity flip)
   - quotation_rule: how reported/quoted speech changes THIS check
   - conditional_rule: how "if / would have been" changes THIS check
   - counterexample: a short review fragment where this check must NOT fire
5. Cover at least: target identification (is the aspect talked about), evaluative polarity, scope handling (negation/quotation/conditional), and one boundary case.

Return strict JSON only, no text outside JSON:
{{"aspect": "{aspect}", "checks": [{{"question": "...", "evidence_type": "...", "positive_cue": "...", "negative_cue": "...", "negation_rule": "...", "quotation_rule": "...", "conditional_rule": "...", "counterexample": "..."}}]}}"""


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
    ap.add_argument("--definitions", default="data/def_pilot/definitions_given.json")
    ap.add_argument("--reviews", default="data/def_pilot/reviews.json")
    ap.add_argument("--out", default="results/def_pilot/compiled_given.json")
    ap.add_argument("--max_new_tokens", type=int, default=2500)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    defs = json.load(open(args.definitions, encoding="utf-8"))
    reviews = json.load(open(args.reviews, encoding="utf-8"))
    review_block = "\n".join(f"{i + 1}. {r['text']}" for i, r in enumerate(reviews))

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    out = {"model": args.model, "aspects": {}}
    for item in tqdm(defs, leave=False, mininterval=30.0, desc="aspects"):
        aspect, definition = item["aspect"], item["definition"]
        messages = [{"role": "user", "content": PROMPT.format(aspect=aspect, definition=definition, reviews=review_block)}]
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
        out["aspects"][aspect] = {"definition": definition,
                                  "checks": parsed.get("checks", []) if parsed else [],
                                  "raw": None if parsed else text}
        print(f"[{aspect}] parsed={parsed is not None} checks={len(out['aspects'][aspect]['checks'])}")
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("saved", args.out)


if __name__ == "__main__":
    sys.exit(main())
