#!/usr/bin/env python3
"""Build DPO preference pairs targeting FORMAT COMPLIANCE, not knowledge.

For each training chunk, run the SFT model once. If its output is
schema-invalid JSON or hallucinates a clause the gold says is absent, that's
a "chosen vs rejected" pair: rejected = the SFT model's actual bad output,
chosen = the corrected (gold-derived) JSON for the same chunk. Chunks where
the SFT model was already correct produce no pair -- DPO only needs to see
the failure modes it's meant to fix.

This deliberately does NOT train on new knowledge (no new gold spans the SFT
stage didn't already see) -- every "chosen" answer is a target the SFT
training data already contained. That is what makes this a fair test of
"does preference tuning fix format compliance", isolated from "did it learn
more clauses."
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from data.prompts import build_messages
from data.schema import CATEGORY_TO_KEY
from eval.metrics import try_parse_json, validate_schema

EXPECTED_KEYS = set(CATEGORY_TO_KEY.values())
ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="base model path")
    ap.add_argument("--adapter-path", required=True, help="trained SFT LoRA adapter")
    ap.add_argument("--train-data", default="data/train/sft_pairs.jsonl")
    ap.add_argument("--out", default="training/dpo_pairs.jsonl")
    ap.add_argument("--max-examples", type=int, default=2000)
    ap.add_argument("--gpu-mem-util", type=float, default=0.75)
    ap.add_argument("--max-lora-rank", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=3072)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=args.model_path, gpu_memory_utilization=args.gpu_mem_util,
              max_model_len=args.max_model_len, enable_lora=True, max_lora_rank=args.max_lora_rank,
              dtype="auto", enforce_eager=True, max_num_seqs=16)
    tok = llm.get_tokenizer()
    lora_req = LoRARequest("sft_adapter", 1, str(ROOT / args.adapter_path))
    sp = SamplingParams(temperature=0.0, max_tokens=1536)

    rows = []
    with open(ROOT / args.train_data) as f:
        for line in f:
            rows.append(json.loads(line))
    if args.max_examples:
        rows = rows[:args.max_examples]

    prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]
    print(f"Generating SFT-model outputs for {len(prompts)} chunks...", file=sys.stderr)
    outputs = llm.generate(prompts, sp, use_tqdm=True, lora_request=lora_req)

    pairs = []
    n_invalid, n_halluc, n_clean = 0, 0, 0
    for row, out in zip(rows, outputs):
        raw = out.outputs[0].text
        parsed, ok = try_parse_json(raw)
        valid = ok and validate_schema(parsed, EXPECTED_KEYS)
        gold_target = row["target"]

        is_bad = False
        if not valid:
            is_bad = True
            n_invalid += 1
        else:
            # hallucination: model predicted a non-empty span for a key gold says is empty
            for key in EXPECTED_KEYS:
                if not gold_target.get(key) and parsed.get(key):
                    is_bad = True
            if is_bad:
                n_halluc += 1

        if is_bad:
            chosen = json.dumps(gold_target, ensure_ascii=False)
            pairs.append({
                "prompt_messages": row["messages"],
                "chosen": chosen,
                "rejected": raw.strip(),
            })
        else:
            n_clean += 1

    print(f"SFT outputs: {n_invalid} schema-invalid, {n_halluc} hallucinated (non-overlapping counts "
          f"weren't double-tracked), {n_clean} clean -> {len(pairs)} DPO pairs", file=sys.stderr)

    out_path = ROOT / args.out
    with open(out_path, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
