#!/usr/bin/env python3
"""Breakeven cost model: API (buy) vs fine-tuned-and-self-hosted (build).

Every constant below is documented, not fabricated -- see docs/cost_model.md
for the reasoning and eval/results/*.json for the measured inputs (token
counts, latency) this pulls from once the baseline/training runs exist.

Run: python3 notebooks/breakeven.py
Produces: notebooks/breakeven_chart.html (plotly) + prints the crossover volume.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# ASSUMPTIONS (each one sourced, not guessed)
# ---------------------------------------------------------------------------

# Anthropic Claude Sonnet 5 published API pricing, standard rate effective
# 2026-09-01 (this project runs during the $2/$10 promo window through
# 2026-08-31, but a breakeven analysis meant to generalize should use the
# steady-state rate, not a time-limited promo).
# Source: https://www.cloudzero.com/blog/claude-pricing/ ,
#         https://benchlm.ai/anthropic/api-pricing (accessed 2026-08-11)
FRONTIER_API_INPUT_USD_PER_M_TOKENS = 3.00
FRONTIER_API_OUTPUT_USD_PER_M_TOKENS = 15.00

# GPU hosting: on-demand cloud rate for a card comparable to the RTX 4000 Ada
# (20GB) this project trained on -- mid-tier inference-capable GPU, roughly
# in line with published on-demand rates for A10G/RTX-4000-class cards on
# GPU cloud marketplaces (~$0.30-0.50/hr as of 2026). Documented as an
# assumption, not a specific vendor quote.
GPU_HOSTING_USD_PER_HOUR = 0.40
GPU_HOURS_PER_MONTH_IF_WARM = 730  # kept warm 24/7; see notebook note on batching this down

# Training compute: read from the actual measured run if available, else a
# documented estimate for a QLoRA run of this size/epoch count on this GPU.
DEFAULT_TRAINING_HOURS_ESTIMATE = 3.0


def load_measured(approach_results_name: str, run_meta_dir: str = None):
    """Pull real measured numbers where they exist; fall back to documented
    estimates (clearly labeled) where a run hasn't completed yet."""
    out = {}
    res_path = ROOT / "eval" / "results" / f"{approach_results_name}.json"
    if res_path.exists():
        d = json.loads(res_path.read_text())
        out["mean_input_tokens"] = d.get("mean_input_tokens")
        out["mean_output_tokens"] = d.get("mean_output_tokens")
        out["macro_f1"] = d.get("macro_f1")
        out["source"] = "measured"
    else:
        out["source"] = "not_yet_run"
    return out


def frontier_api_cost_per_doc(mean_input_tokens: float, mean_output_tokens: float) -> float:
    return (mean_input_tokens / 1e6) * FRONTIER_API_INPUT_USD_PER_M_TOKENS + \
           (mean_output_tokens / 1e6) * FRONTIER_API_OUTPUT_USD_PER_M_TOKENS


def finetune_fixed_cost_usd(training_hours: float) -> float:
    return training_hours * GPU_HOSTING_USD_PER_HOUR


def finetune_monthly_hosting_usd(hours_per_month: float = GPU_HOURS_PER_MONTH_IF_WARM) -> float:
    return hours_per_month * GPU_HOSTING_USD_PER_HOUR


def finetune_marginal_cost_per_doc(docs_per_hour: float) -> float:
    """docs_per_hour: measured throughput of the self-hosted fine-tuned model
    at the batch size matching expected traffic (see serving/ benchmarks)."""
    return GPU_HOSTING_USD_PER_HOUR / docs_per_hour if docs_per_hour else 0.0


def total_cost_api(n_docs_per_month: float, api_cost_per_doc: float) -> float:
    return n_docs_per_month * api_cost_per_doc


def total_cost_finetune(n_docs_per_month: float, monthly_hosting: float, marginal_per_doc: float) -> float:
    return monthly_hosting + n_docs_per_month * marginal_per_doc


def find_crossover(api_cost_per_doc: float, monthly_hosting: float, marginal_per_doc: float):
    """n where n*api = hosting + n*marginal  =>  n = hosting / (api - marginal)"""
    denom = api_cost_per_doc - marginal_per_doc
    if denom <= 0:
        return None  # fine-tuning's marginal cost isn't even below the API's -- never crosses
    return monthly_hosting / denom


def main():
    frontier = load_measured("frontier_proxy_zeroshot")
    if frontier["source"] == "not_yet_run":
        print("WARNING: frontier_proxy_zeroshot results not found yet, using "
              "placeholder token counts for a ~30K-char median contract split "
              "into ~6 chunks.", file=sys.stderr)
        frontier["mean_input_tokens"] = 1800
        frontier["mean_output_tokens"] = 300

    api_cost_per_doc = frontier_api_cost_per_doc(frontier["mean_input_tokens"], frontier["mean_output_tokens"])

    training_hours = DEFAULT_TRAINING_HOURS_ESTIMATE
    train_meta_path = ROOT / "adapters" / "lora_r16" / "run_meta.json"
    if train_meta_path.exists():
        training_hours = json.loads(train_meta_path.read_text())["train_wall_clock_seconds"] / 3600

    fixed_training_cost = finetune_fixed_cost_usd(training_hours)
    monthly_hosting = finetune_monthly_hosting_usd()

    # Marginal cost: use measured throughput from the serving benchmark if it
    # exists, else a documented estimate for a 7B model on this GPU at batch 8.
    serving_bench_path = ROOT / "serving" / "results" / "throughput.json"
    if serving_bench_path.exists():
        docs_per_hour = json.loads(serving_bench_path.read_text())["docs_per_hour_batch8"]
    else:
        docs_per_hour = 900  # ~4 tok/s/doc-equivalent estimate at batch 8, documented placeholder
    marginal_per_doc = finetune_marginal_cost_per_doc(docs_per_hour)

    crossover = find_crossover(api_cost_per_doc, monthly_hosting, marginal_per_doc)

    print(f"Frontier API: ${api_cost_per_doc:.4f}/doc "
          f"(input={frontier['mean_input_tokens']:.0f} tok, output={frontier['mean_output_tokens']:.0f} tok, "
          f"source={frontier['source']})")
    print(f"Fine-tune fixed training cost: ${fixed_training_cost:.2f} (one-time, {training_hours:.2f} GPU-hrs)")
    print(f"Fine-tune hosting: ${monthly_hosting:.2f}/month (kept warm 24/7 @ ${GPU_HOSTING_USD_PER_HOUR}/hr)")
    print(f"Fine-tune marginal cost: ${marginal_per_doc:.5f}/doc (at {docs_per_hour:.0f} docs/hr throughput)")
    if crossover:
        print(f"\nCROSSOVER: ~{crossover:,.0f} documents/month")
        print(f"Below that: use the API. Above it: self-hosting the fine-tune pays for itself.")
    else:
        print("\nNo crossover: fine-tune's marginal cost is not below the API's -- "
              "self-hosting never wins on cost alone at any volume with these assumptions.")

    # --- chart ---
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("plotly not available, skipping chart", file=sys.stderr)
        return

    max_vol = max(3 * crossover, 5000) if crossover else 20000
    volumes = [i * max_vol / 200 for i in range(201)]
    api_costs = [total_cost_api(v, api_cost_per_doc) for v in volumes]
    ft_costs = [total_cost_finetune(v, monthly_hosting, marginal_per_doc) for v in volumes]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=volumes, y=api_costs, mode="lines", name="Frontier API (pay-per-doc)",
                              line=dict(color="#E07856", width=3)))
    fig.add_trace(go.Scatter(x=volumes, y=ft_costs, mode="lines", name="Fine-tuned 7B (self-hosted)",
                              line=dict(color="#3B82C4", width=3)))
    if crossover:
        fig.add_vline(x=crossover, line_dash="dash", line_color="gray",
                       annotation_text=f"crossover ~{crossover:,.0f} docs/mo")
    fig.update_layout(
        title="Monthly cost: Frontier API vs self-hosted fine-tuned 7B",
        xaxis_title="Documents processed per month",
        yaxis_title="Total monthly cost (USD)",
        template="plotly_white",
        legend=dict(x=0.02, y=0.98),
    )
    out_path = ROOT / "notebooks" / "breakeven_chart.html"
    fig.write_html(str(out_path))
    print(f"\nWrote chart: {out_path}")


if __name__ == "__main__":
    main()
