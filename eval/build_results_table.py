#!/usr/bin/env python3
"""Aggregate every eval/results/<approach>.json into the single comparison
table the whole project is building toward (the table in the pitch doc:
Clause F1 / Exact-match / Schema-valid% / Hallucinated-clause-rate /
Null-recall / p95 latency / $/1k docs, one row per approach)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from notebooks.breakeven import frontier_api_cost_per_doc, GPU_HOSTING_USD_PER_HOUR

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# display order matches the pitch doc's table
DISPLAY_ORDER = [
    "regex_heuristic",
    "frontier_proxy_zeroshot",
    "frontier_proxy_fewshot_schema",
    "base_7b_zeroshot",
    "deberta_extractive",
    "sft_lora_r16",
    "sft_lora_r16_hard_negatives",
    "sft_lora_r16_dpo",
    "sft_lora_r16_dpo_constrained",
    "sft_lora_r16_dpo_awq4bit",
]

COLUMNS = [
    ("macro_f1", "Clause F1 (macro)"),
    ("exact_match_pct", "Exact-match %"),
    ("schema_valid_pct", "Schema-valid %"),
    ("hallucination_rate", "Hallucinated-clause rate"),
    ("null_recall", "Null-recall (absent clauses)"),
    ("p95_latency_s", "p95 latency (s)"),
    ("_cost_per_1k", "$/1k docs"),
]


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def main():
    rows = []
    for name in DISPLAY_ORDER:
        p = RESULTS_DIR / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        if d.get("mean_input_tokens") is not None:
            cost_per_doc = frontier_api_cost_per_doc(d["mean_input_tokens"], d.get("mean_output_tokens", 0)) \
                if "frontier" in name else None
            d["_cost_per_1k"] = cost_per_doc * 1000 if cost_per_doc is not None else None
        rows.append((name, d))

    # also pick up any result files not in DISPLAY_ORDER (keeps this future-proof)
    known = {n for n, _ in rows}
    for p in sorted(RESULTS_DIR.glob("*.json")):
        if p.stem not in known:
            rows.append((p.stem, json.loads(p.read_text())))

    header = ["Approach"] + [label for _, label in COLUMNS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, d in rows:
        cells = [name]
        for key, _ in COLUMNS:
            cells.append(fmt(d.get(key)))
        lines.append("| " + " | ".join(cells) + " |")

    table_md = "\n".join(lines)
    print(table_md)
    out_path = Path(__file__).resolve().parent.parent / "docs" / "results_table.md"
    out_path.write_text(table_md + "\n")
    print(f"\nWrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
