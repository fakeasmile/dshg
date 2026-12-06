"""Inspect candidate spans and donor naturalness."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PILOT_DIR, read_jsonl  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=PILOT_DIR)
    p.add_argument("--min_len", type=int, default=5)
    p.add_argument("--limit", type=int, default=15)
    args = p.parse_args()

    rows = read_jsonl(args.out_dir / "candidates.jsonl")
    seen = set()
    lines = []
    for r in rows:
        key = (int(r["doc_id"]), int(r["span_id"]))
        if key in seen:
            continue
        if int(r["end"]) - int(r["start"]) < args.min_len:
            continue
        seen.add(key)
        lines.append(
            f"{r['source']:7s} len={int(r['end']) - int(r['start']):2d} "
            f"span={r['span_text']!r} donors={r['donors']!r}"
        )
        if len(lines) >= args.limit:
            break
    text = "\n".join(lines)
    print(text)
    (args.out_dir / "donor_report.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
