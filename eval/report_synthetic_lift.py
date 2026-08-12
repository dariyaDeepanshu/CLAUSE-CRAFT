#!/usr/bin/env python3
"""Compare two trained SFT runs' eval results to report exactly how much
synthetic augmentation helped -- run this after training both
training/configs/lora_r16.yaml (real data only) and a
lora_r16_with_synthetic.yaml (real + verified synthetic) and evaluating both
through the standard harness."""
import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main():
    ap_without = sys.argv[1] if len(sys.argv) > 1 else "sft_lora_r16"
    ap_with = sys.argv[2] if len(sys.argv) > 2 else "sft_lora_r16_with_synthetic"

    p_without = RESULTS_DIR / f"{ap_without}.json"
    p_with = RESULTS_DIR / f"{ap_with}.json"
    if not p_without.exists() or not p_with.exists():
        print(f"Need both {p_without} and {p_with} to exist -- run both configs "
              f"through eval/harness.py first.", file=sys.stderr)
        sys.exit(1)

    d_without = json.loads(p_without.read_text())
    d_with = json.loads(p_with.read_text())

    print(f"Macro-F1 without synthetic: {d_without['macro_f1']:.4f}")
    print(f"Macro-F1 with synthetic:    {d_with['macro_f1']:.4f}")
    delta = d_with['macro_f1'] - d_without['macro_f1']
    print(f"Delta: {delta:+.4f} ({'lift' if delta > 0 else 'regression' if delta < 0 else 'no change'})")

    # per-class breakdown -- the pitch specifically asks where synthetic data
    # helped and where it introduced style artifacts, not just the aggregate
    pc_without = d_without.get("per_class_f1", {})
    pc_with = d_with.get("per_class_f1", {})
    deltas = sorted(
        ((k, pc_with.get(k, 0) - pc_without.get(k, 0)) for k in pc_without),
        key=lambda x: -abs(x[1]),
    )
    print("\nLargest per-class F1 deltas (with synthetic - without):")
    for k, d in deltas[:15]:
        print(f"  {d:+.3f}  {k}")

    report = {
        "without_synthetic": ap_without, "with_synthetic": ap_with,
        "macro_f1_without": d_without["macro_f1"], "macro_f1_with": d_with["macro_f1"],
        "delta": delta, "per_class_deltas": dict(deltas),
    }
    out = RESULTS_DIR / "synthetic_lift_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
