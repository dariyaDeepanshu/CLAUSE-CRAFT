#!/usr/bin/env python3
"""Merge verified synthetic pairs into the real SFT training set, producing
data/train/sft_pairs_with_synthetic.jsonl -- a separate file (never
overwrites the real-only set) so the "+ synthetic" training config and the
real-only config can be trained and compared head-to-head."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data/train/sft_pairs.jsonl"
SYNTH = ROOT / "data/synthetic/synthetic_pairs.jsonl"
OUT = ROOT / "data/train/sft_pairs_with_synthetic.jsonl"


def main():
    real_lines = REAL.read_text().splitlines()
    synth_lines = SYNTH.read_text().splitlines() if SYNTH.exists() else []
    OUT.write_text("\n".join(real_lines + synth_lines) + "\n")
    print(f"{len(real_lines)} real + {len(synth_lines)} synthetic = "
          f"{len(real_lines) + len(synth_lines)} total -> {OUT}")


if __name__ == "__main__":
    main()
