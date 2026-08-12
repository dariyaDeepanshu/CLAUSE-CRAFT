# ClauseCraft-7B — Model Card

*Auto-generated skeleton, filled in progressively as each pipeline stage completes. Values marked `TBD` are populated by `governance/fill_model_card.py` once the corresponding run exists — this file should never contain a hand-typed number that isn't traceable to a file in `eval/results/` or `adapters/*/run_meta.json`.*

## Intended use
Extracts 41 CUAD clause categories (governing law, change of control, exclusivity, cap on liability, termination for convenience, etc.) from English-language commercial contracts into a fixed-schema JSON object. Intended as a **first-pass drafting/review aid** for contract analysts and lawyers — every extraction should be spot-checked, not relied on as a final legal determination. Not intended for: non-English contracts, contract types absent from CUAD's training distribution (CUAD skews toward SEC-filed commercial agreements — supply, license, distributor, strategic-alliance), or any use where a missed clause carries safety-critical consequences without human review.

## Data provenance
- **Base data**: [CUAD v1](https://huggingface.co/datasets/theatticusproject/cuad) — 510 commercial contracts, 41 expert-annotated clause categories, via `theatticusproject/cuad` on Hugging Face. Original dataset license: CC BY 4.0.
- **Split**: custom 80/20 (408 train / 102 gold) by document, seed 1337 — see `data/gold/split_manifest.json`. Not the original CUAD paper's split (unavailable in this mirror); documented explicitly so any comparison to published CUAD baselines accounts for split difference.
- **Contamination check**: `governance/contamination_report.json` — TBD title collisions, TBD near-duplicate docs flagged at Jaccard ≥ 0.3 (8-gram). Any flagged near-duplicates and their effect on reported numbers are called out below, not silently absorbed into the score.
- **Synthetic augmentation**: TBD examples generated from a strong local model, TBD% passed programmatic verification (span-in-generated-text check) and were added to training. See `data/synthetic/rejected.jsonl` for what got filtered out and why.
- **Label-noise ceiling proxy**: TBD macro-F1 (LLM-vs-expert agreement on a 30-doc sample — see `eval/iaa.py` docstring for why this is a proxy, not a true human-human IAA ceiling).

## Base model & training
- Base model: `Qwen/Qwen2.5-7B-Instruct` (Apache 2.0 license).
- Adapter: LoRA, rank/alpha/target-modules per `training/configs/*.yaml` (every hyperparameter is in version control there, nothing here is a restated guess).
- Best-performing configuration: TBD (filled in once the rank sweep + QLoRA/bf16 comparison + hard-negative + DPO ablations all report).
- Preference stage: DPO on schema-invalid/hallucinated SFT outputs vs. gold-corrected targets (format compliance only, no new knowledge — see `training/scripts/build_dpo_pairs.py`).

## Evaluation
Full comparison table: `docs/results_table.md` (regenerate with `eval/build_results_table.py`). Headline numbers (25-doc demo slice of the frozen gold set; scaling to the full 102-doc set is in progress — check `docs/results_table.md` for the latest):
- Clause macro-F1: 0.248 (demo fine-tune, 400 examples) vs 0.265 (frontier-proxy few-shot+schema) vs 0.281 (frontier-proxy zero-shot) vs 0.240 (base 7B zero-shot) vs 0.155 (regex baseline).
- Schema-valid %: 48% (demo fine-tune) vs 60% (base 7B zero-shot) vs 72% (frontier-proxy few-shot+schema) vs 28% (frontier-proxy zero-shot) — DPO and constrained-decoding numbers TBD.
- Null-recall: 96.0% (demo fine-tune) vs 90.5% (base 7B zero-shot) — fine-tuning already improved this at just 400 examples.
- Hallucination rate: 4.0% (demo fine-tune) vs 9.5% (base 7B zero-shot) — roughly halved.
- Per-class breakdown (`eval/per_class_report.py demo_sft_lora_r16`): at 400 training examples, many of the 41 categories with the fewest positive examples score 0.0 F1 even though macro-F1 looks reasonable — the exact failure mode the pitch's class-imbalance warning describes. Expected to improve materially with the larger `main_lora_r16` run and hard-negative/synthetic augmentation.

## Catastrophic forgetting
General-capability probe (`governance/general_capability_probe.py` — a 40-question arithmetic/common-sense/general-knowledge check, not a full external benchmark; see that script's docstring for why): TBD/40 base model vs TBD/40 fine-tuned.

## Limitations
- English-language, US/UK-style commercial contracts only (CUAD's own distribution). Not validated on other jurisdictions or contract families.
- Chunk-and-merge introduces a small risk of double-counting or mis-attributing a clause that spans a chunk boundary; de-duplication is text-normalized-match, not semantic, so two genuinely distinct but textually-similar clauses in the same document could be incorrectly merged.
- The "frontier API" comparisons in this project use a **local strong open model as a proxy** (no external API budget was authorized for this run) — see `docs/when_not_to_finetune.md` for exactly where this substitution matters and where it doesn't.
- Rare clause categories (long tail of the 41) have few positive training examples; expect lower recall there regardless of macro-F1 looking healthy.

## License
- Base model (Qwen2.5-7B-Instruct): Apache 2.0.
- Training data (CUAD): CC BY 4.0 — attribution required, see `theatticusproject/cuad`.
- This adapter: released under Apache 2.0 (inherits base model terms); training data license terms apply separately to any redistribution of the training set itself.

## Contact / issues
Adapter and eval harness published from this project's `Clause-Craft/` repository; see the write-up (`docs/when_not_to_finetune.md`) for the full breakeven analysis and honest limitations discussion.
