#!/usr/bin/env python3
"""Per-class F1 breakdown for one approach -- the number macro-F1 hides.
Sorted worst-to-best so rare-category failures (the ones a good macro-F1
can mask) are the first thing you see."""
import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main():
    approach = sys.argv[1] if len(sys.argv) > 1 else "demo_sft_lora_r16"
    p = RESULTS_DIR / f"{approach}.json"
    if not p.exists():
        print(f"No results file at {p}", file=sys.stderr)
        sys.exit(1)
    d = json.loads(p.read_text())
    per_class = d.get("per_class_f1", {})
    rows = sorted(per_class.items(), key=lambda x: x[1])
    print(f"{approach}: macro_f1={d['macro_f1']:.3f}, {len(rows)} categories\n")
    print(f"{'category':45s} f1")
    for k, v in rows:
        print(f"{k:45s} {v:.3f}")


if __name__ == "__main__":
    main()
