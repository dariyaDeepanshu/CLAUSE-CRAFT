# Cost model assumptions

Every number in the breakeven notebook traces back to one of the assumptions
below. Change an assumption, rerun `notebooks/breakeven.py`, the chart and
crossover point update together -- nothing is hand-typed into the chart.

## Frontier API (buy)
- Pricing tier: mid-size frontier model, blended input/output pricing
  (documented per-run in `eval/results/*.json` -> `mean_input_tokens` /
  `mean_output_tokens`, multiplied by the vendor's published $/M-token rates).
- No fixed cost. Cost scales linearly with document volume: `$/doc x N`.
- Because this project used a **local model as a frontier-API proxy** (no
  external API budget was authorized for this run -- see model card), the
  breakeven notebook's "API" line uses *published* frontier API list prices
  applied to this project's own measured token counts per document, not a
  bill we actually paid. This is flagged wherever the chart is shown.

## Fine-tuned 7B (build)
Fixed costs (one-time, amortized):
- Training compute: GPU-hours actually measured (`run_meta.json` ->
  `train_wall_clock_seconds`) x an assumed on-demand $/GPU-hr rate for a
  comparable card (documented in the notebook, not hidden in a constant).
- Data prep / engineering time: out of scope for the dollar figure (a real
  team would amortize this too, but it's a one-time sunk cost independent of
  volume and doesn't change the crossover point's *shape*, only its offset).

Ongoing costs:
- GPU hosting: $/hr for a single inference-capable GPU, converted to a
  monthly figure assuming the endpoint stays warm (not spun up per-request).
- Marginal cost per document: measured throughput (tokens/sec at the batch
  size that matches expected traffic) converted to $/doc -- this is small
  relative to the fixed hosting cost, which is the whole point: fine-tuning's
  economics are dominated by the fixed cost, API's are dominated by the
  marginal cost.

## What the crossover point means
Below the crossover volume, the API's pure marginal-cost line is cheaper
than fine-tuning's (fixed hosting + tiny marginal) line. Above it, the fixed
hosting cost is amortized over enough documents that fine-tuning wins.

This is a **cost** crossover only. It does not by itself justify a
fine-tuning decision -- see the write-up (`docs/when_not_to_finetune.md`) for
the accuracy, latency, and operational-risk considerations that can move the
real-world decision away from the pure cost-minimizing volume.
