# ClauseCraft

Fine-tuned 7B open model that extracts 41 CUAD clause categories from
commercial contracts into validated structured JSON, benchmarked against a
local frontier-proxy model, a small-model zero-shot baseline, a regex
baseline, and a DeBERTa extractive baseline — with a full cost/accuracy
breakeven analysis for the fine-tune-vs-API decision.

Status and every number in this repo is real, measured on this machine's
single RTX 4000 Ada (20GB) GPU — nothing here is a fabricated placeholder
table. Where a run hasn't completed yet, files say `TBD` rather than a made-up
number.

## Layout
```
data/            CUAD parsing, chunking, prompt templates, instruction pairs, synthetic augmentation
eval/            metrics.py (core scoring), harness.py (CLI), predict_common.py (shared driver), iaa.py
baselines/       regex_heuristic.py, llm_baseline.py (frontier-proxy + base 7B), deberta_extractive.py
training/        configs/*.yaml (every hyperparameter), scripts/ (SFT, DPO pair-building, DPO training)
serving/         vLLM latency/throughput benchmarks, quantization comparisons
governance/      contamination check, general-capability (forgetting) probe, model card
notebooks/       breakeven.py (cost model) -> breakeven_chart.html
docs/            cost_model.md, results_table.md, when_not_to_finetune.md
adapters/        trained LoRA adapters + run_meta.json (hyperparameters + wall-clock time actually used)
predictions/     per-approach prediction JSON, one file per gold document
model_card/      MODEL_CARD.md
```

## Reproducing end to end
```
source .venv/bin/activate
python3 data/prepare_cuad.py                 # parse CUAD_v1.json -> train/gold split (frozen)
python3 data/build_instructions.py           # -> data/train/sft_pairs.jsonl
python3 baselines/regex_heuristic.py && python3 eval/harness.py --approach regex_heuristic --pred-dir predictions/regex_heuristic

python3 baselines/llm_baseline.py --model-path <14B-AWQ path> --approach frontier_proxy_zeroshot --mode zeroshot --quantization awq
python3 baselines/llm_baseline.py --model-path <14B-AWQ path> --approach frontier_proxy_fewshot_schema --mode fewshot_schema --quantization awq
python3 baselines/llm_baseline.py --model-path <7B path> --approach base_7b_zeroshot --mode zeroshot
python3 baselines/deberta_extractive.py --train --predict

python3 training/scripts/train_sft.py --config training/configs/lora_r16.yaml
python3 training/scripts/build_dpo_pairs.py --model-path <7B path> --adapter-path adapters/lora_r16
python3 training/scripts/train_dpo.py --sft-adapter adapters/lora_r16 --dpo-pairs training/dpo_pairs.jsonl

python3 serving/benchmark_latency.py --model-path <7B path> --adapter-path adapters/lora_r16_dpo --label sft_lora_fp16_batch
python3 governance/contamination_check.py
python3 governance/general_capability_probe.py --model-path <7B path> --label base_7b
python3 governance/general_capability_probe.py --model-path <7B path> --adapter-path adapters/lora_r16_dpo --label finetuned_7b

python3 eval/build_results_table.py
python3 notebooks/breakeven.py
```

See `docs/when_not_to_finetune.md` for the write-up this whole pipeline exists to support.
