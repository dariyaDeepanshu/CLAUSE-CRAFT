#!/usr/bin/env python3
"""DPO stage on top of the SFT LoRA adapter, using pairs from
build_dpo_pairs.py. Targets format compliance (schema validity +
hallucination suppression), not new knowledge -- see that script's docstring.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--sft-adapter", required=True)
    ap.add_argument("--dpo-pairs", default="training/dpo_pairs.jsonl")
    ap.add_argument("--output-dir", default="adapters/lora_r16_dpo")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    from trl import DPOTrainer, DPOConfig
    from datasets import Dataset

    hf_cache = str(ROOT / "hf_cache")
    quant_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, cache_dir=hf_cache)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(args.base_model, cache_dir=hf_cache,
                                                 quantization_config=quant_cfg, device_map={"": 0})
    # load the SFT adapter as the starting point, keep it trainable for DPO
    model = PeftModel.from_pretrained(base, str(ROOT / args.sft_adapter), is_trainable=True)

    rows = []
    with open(ROOT / args.dpo_pairs) as f:
        for line in f:
            rec = json.loads(line)
            prompt = tokenizer.apply_chat_template(rec["prompt_messages"], tokenize=False, add_generation_prompt=True)
            rows.append({"prompt": prompt, "chosen": rec["chosen"], "rejected": rec["rejected"]})
    print(f"Loaded {len(rows)} DPO pairs", file=sys.stderr)
    ds = Dataset.from_list(rows)

    out_dir = ROOT / args.output_dir
    dpo_config = DPOConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.learning_rate,
        beta=args.beta,
        max_length=2048,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        bf16=True,
        gradient_checkpointing=True,
        precompute_ref_log_probs=True,
        report_to=[],
    )
    trainer = DPOTrainer(model=model, args=dpo_config, train_dataset=ds, processing_class=tokenizer)
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved DPO adapter to {out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
