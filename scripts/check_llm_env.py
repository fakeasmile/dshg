r"""Check the AutoDL LLM scoring environment before loading the 9B model.

Run from the repo root:
    python scripts/check_llm_env.py --model_path /root/autodl-tmp/glm-4-9b-chat
        --views results/pilot/views.jsonl --concepts_csv data/concepts/concepts.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import build_chat_messages, load_concepts, read_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=Path("/root/autodl-tmp/glm-4-9b-chat"))
    p.add_argument("--views", type=Path, default=Path("views.jsonl"))
    p.add_argument("--concepts_csv", type=Path, default=Path("concepts.csv"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    missing: List[str] = []
    print("=== AutoDL LLM environment check ===")
    print(f"model_path: {args.model_path}")
    if not args.model_path.exists():
        missing.append(f"model directory missing: {args.model_path}")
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

    for module in ("torch", "transformers", "vllm"):
        try:
            mod = __import__(module)
            print(f"{module:12s} {getattr(mod, '__version__', 'unknown')}")
        except Exception as exc:  # noqa: BLE001
            print(f"{module:12s} MISSING ({exc})")
            missing.append(f"{module} missing")

    try:
        import torch

        print(f"cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"gpu={torch.cuda.get_device_name(0)}  mem={props.total_memory / 1e9:.1f} GB")
    except Exception:  # noqa: BLE001
        pass

    print(f"concepts_csv: {args.concepts_csv}")
    if not args.concepts_csv.exists():
        missing.append("concepts CSV missing")
        concepts = []
    else:
        concepts = load_concepts(args.concepts_csv)
        print(f"  concepts={len(concepts)}")
        if len(concepts) != 132:
            missing.append(f"expected 132 concepts, got {len(concepts)}")

    print(f"views: {args.views}")
    if not args.views.exists():
        missing.append("views.jsonl missing")
        views = []
    else:
        views = read_jsonl(args.views)
        print(f"  views={len(views)}")
        if not views:
            missing.append("views.jsonl is empty")

    if views and concepts:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
            level_ids = [tokenizer.encode(x, add_special_tokens=False)[0] for x in ("1", "2", "3")]
            print(f"level_token_ids={level_ids}")
            view = views[0]
            messages = build_chat_messages(view["content"], view["chinese"], None)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "\n"
            n_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            print(f"example_prompt_tokens={n_tokens}")
            if n_tokens > 1024:
                print("[warn] prompt longer than max_model_len=1024; lower it or shorten content")
        except Exception as exc:  # noqa: BLE001
            print(f"tokenizer/prompt check failed: {exc}")
            missing.append("tokenizer/chat template check failed")

    if missing:
        print("MISSING:")
        for item in missing:
            print("  -", item)
        sys.exit(1)
    print("READY")


if __name__ == "__main__":
    main()
