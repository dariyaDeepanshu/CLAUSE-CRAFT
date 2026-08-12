#!/usr/bin/env python3
"""Runnable eval harness: scores a directory of predictions against the frozen
gold set and prints/saves the full results-table row for one approach.

Prediction directory contract (what every baseline/serving script must produce):
  predictions/<approach>/<doc_slug>.json   -- {"prediction": {41 keys -> [spans]},
                                                "schema_valid": bool,
                                                "raw_output": str (optional),
                                                "latency_seconds": float,
                                                "n_input_tokens": int (optional),
                                                "n_output_tokens": int (optional)}

Usage:
  python3 eval/harness.py --approach regex_heuristic --pred-dir predictions/regex_heuristic
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.schema import CATEGORY_TO_KEY
from eval.metrics import score_document, aggregate

GOLD_PATH = Path(__file__).resolve().parent.parent / "data" / "gold" / "gold_docs.json"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "eval" / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)


def slugify(title: str) -> str:
    import re
    return re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")[:120]


def load_gold(limit: int = None):
    docs = json.loads(GOLD_PATH.read_text())
    if limit:
        docs = docs[:limit]
    return {slugify(d["title"]): d for d in docs}


# --- cost model: $ per 1k docs. See docs/cost_model.md for the assumptions
# behind every number here (GPU $/hr, API $/token, tokens/doc estimates).
COST_MODEL = {
    # name -> dict; filled in by run_costs.py / documented per-approach
}


def run(approach: str, pred_dir: Path, limit: int = None):
    gold = load_gold(limit=limit)
    per_class = {}
    latencies = []
    n_schema_valid = 0
    n_docs_scored = 0
    n_docs_missing = 0
    input_toks, output_toks = [], []

    for slug, doc in gold.items():
        pred_path = pred_dir / f"{slug}.json"
        if not pred_path.exists():
            n_docs_missing += 1
            # missing prediction = worst case: treated as empty prediction, not skipped,
            # so an approach can't inflate its score by silently failing on hard docs.
            pred = {k: [] for k in CATEGORY_TO_KEY.values()}
            schema_valid = False
        else:
            rec = json.loads(pred_path.read_text())
            pred = rec.get("prediction") or {k: [] for k in CATEGORY_TO_KEY.values()}
            schema_valid = bool(rec.get("schema_valid", False))
            if "latency_seconds" in rec and rec["latency_seconds"] is not None:
                latencies.append(rec["latency_seconds"])
            if rec.get("n_input_tokens") is not None:
                input_toks.append(rec["n_input_tokens"])
            if rec.get("n_output_tokens") is not None:
                output_toks.append(rec["n_output_tokens"])

        n_docs_scored += 1
        n_schema_valid += int(schema_valid)
        score_document(pred, doc["clauses"], per_class)

    metrics = aggregate(per_class)
    metrics["approach"] = approach
    metrics["n_docs_scored"] = n_docs_scored
    metrics["n_docs_missing_prediction"] = n_docs_missing
    metrics["schema_valid_pct"] = n_schema_valid / n_docs_scored if n_docs_scored else 0.0
    if latencies:
        latencies_sorted = sorted(latencies)
        metrics["p50_latency_s"] = statistics.median(latencies_sorted)
        metrics["p95_latency_s"] = latencies_sorted[min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))]
        metrics["mean_latency_s"] = sum(latencies) / len(latencies)
    if input_toks:
        metrics["mean_input_tokens"] = sum(input_toks) / len(input_toks)
    if output_toks:
        metrics["mean_output_tokens"] = sum(output_toks) / len(output_toks)

    out_path = RESULTS_DIR / f"{approach}.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class_f1"}, indent=2))
    print(f"\nWrote {out_path}", file=sys.stderr)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True)
    ap.add_argument("--pred-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.approach, args.pred_dir, limit=args.limit)
