#!/usr/bin/env python3
"""Quantifies the hard-negative mining already baked into
data/build_instructions.py: how many training examples are pure absent-clause
chunks (all 41 keys empty) vs at-least-one-present, and the per-category
absent-rate distribution -- the numbers behind the pitch's "documents where
clauses are ABSENT, so the model learns to emit null" requirement.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.schema import CATEGORY_TO_KEY

SFT_PATH = Path(__file__).resolve().parent / "train" / "sft_pairs.jsonl"


def main():
    n_examples = 0
    n_pure_negative = 0
    present_counts = Counter()
    absent_counts = Counter()

    with open(SFT_PATH) as f:
        for line in f:
            rec = json.loads(line)
            n_examples += 1
            target = rec["target"]
            n_present_here = sum(1 for v in target.values() if v)
            if n_present_here == 0:
                n_pure_negative += 1
            for key in CATEGORY_TO_KEY.values():
                if target.get(key):
                    present_counts[key] += 1
                else:
                    absent_counts[key] += 1

    print(f"Total chunk-level training examples: {n_examples}")
    print(f"Pure hard-negative examples (all 41 keys empty): {n_pure_negative} "
          f"({100*n_pure_negative/n_examples:.1f}%)")
    print()
    print("Per-category absent-rate (fraction of chunks where this category has "
          "no span) -- this is the null signal the model sees per category, "
          "independent of whether the whole chunk is a pure negative:")
    rows = []
    for key in CATEGORY_TO_KEY.values():
        total = present_counts[key] + absent_counts[key]
        rate = absent_counts[key] / total if total else 0
        rows.append((key, rate, present_counts[key]))
    rows.sort(key=lambda r: r[1])
    print(f"{'category':45s} {'absent_rate':>12s} {'n_present':>10s}")
    for key, rate, n_present in rows:
        print(f"{key:45s} {rate:12.3f} {n_present:10d}")

    rare = [r for r in rows if r[2] < 30]
    print(f"\n{len(rare)}/41 categories have fewer than 30 positive training "
          f"examples -- these are the categories macro-F1 can hide poor "
          f"performance on. See docs/when_not_to_finetune.md.")


if __name__ == "__main__":
    main()
