#!/usr/bin/env python3
"""Merge a trained LoRA adapter into its base model, then quantize the merged
weights to AWQ 4-bit -- the FP16 -> AWQ step of the serving comparison.

python3 serving/merge_and_quantize.py --base-model Qwen/Qwen2.5-7B-Instruct \
    --adapter-path adapters/lora_r16_dpo --out-dir adapters/lora_r16_dpo_merged \
    --awq-out-dir adapters/lora_r16_dpo_awq4bit
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent


def merge(base_model: str, adapter_path: str, out_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    hf_cache = str(ROOT / "hf_cache")
    base = AutoModelForCausalLM.from_pretrained(base_model, cache_dir=hf_cache, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(ROOT / adapter_path))
    merged = model.merge_and_unload()
    out_path = ROOT / out_dir
    merged.save_pretrained(str(out_path))
    tok = AutoTokenizer.from_pretrained(base_model, cache_dir=hf_cache)
    tok.save_pretrained(str(out_path))
    print(f"Merged model saved to {out_path}", file=sys.stderr)
    return out_path


def quantize_awq(merged_dir: Path, awq_out_dir: str, calib_samples: int = 128):
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer
    import json

    out_path = ROOT / awq_out_dir
    tok = AutoTokenizer.from_pretrained(str(merged_dir))
    model = AutoAWQForCausalLM.from_pretrained(str(merged_dir))

    # calibrate on this project's own training-distribution text -- calibrating
    # a legal-contract quantization on generic web text would be a silent
    # domain mismatch that no one would notice until accuracy dropped.
    calib_texts = []
    with open(ROOT / "data/train/sft_pairs.jsonl") as f:
        for i, line in enumerate(f):
            if i >= calib_samples:
                break
            rec = json.loads(line)
            calib_texts.append(rec["messages"][-1]["content"])

    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}
    model.quantize(tok, quant_config=quant_config, calib_data=calib_texts)
    model.save_quantized(str(out_path))
    tok.save_pretrained(str(out_path))
    print(f"AWQ-quantized model saved to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--out-dir", required=True, help="merged fp16/bf16 model output dir")
    ap.add_argument("--awq-out-dir", required=True)
    ap.add_argument("--calib-samples", type=int, default=128)
    args = ap.parse_args()

    merged_dir = merge(args.base_model, args.adapter_path, args.out_dir)
    quantize_awq(merged_dir, args.awq_out_dir, args.calib_samples)
