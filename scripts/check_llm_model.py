r"""Smoke-test a HuggingFace LLM before training.

Prints the config/model class and a forward-pass shape.  If AutoModel fails,
tries AutoModelForCausalLM and uses its text backbone.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, required=True)
    args = p.parse_args()
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(str(args.model_path), trust_remote_code=True)
    print("model_type:", getattr(cfg, "model_type", None))
    print("architectures:", getattr(cfg, "architectures", None))
    print("hidden_size:", getattr(cfg, "hidden_size", None), "num_layers:", getattr(cfg, "num_hidden_layers", None))

    tok = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(["测试文本", "这是一个更长的中文句子。"], return_tensors="pt", padding=True, truncation=True, max_length=32)

    base = None
    try:
        base = AutoModel.from_pretrained(str(args.model_path), trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
        print("AutoModel:", type(base).__name__)
    except Exception as e:  # noqa: BLE001
        print("AutoModel failed:", type(e).__name__, str(e)[:300])
        lm = AutoModelForCausalLM.from_pretrained(str(args.model_path), trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
        base = getattr(lm, "model", lm)
        print("CausalLM fallback:", type(base).__name__)

    base.eval()
    enc = {k: v.to(next(base.parameters()).device) for k, v in enc.items()}
    with torch.no_grad():
        out = base(**enc)
    h = out.last_hidden_state
    print("last_hidden_state:", tuple(h.shape), h.dtype)
    print("OK")


if __name__ == "__main__":
    main()
