#!/usr/bin/env python3
"""LoRA / QLoRA SFT trainer, driven entirely by a YAML config (every
hyperparameter goes in training/configs/*.yaml, nothing hardcoded here) so
the LoRA rank sweep and the QLoRA-vs-LoRA comparison are just different
config files pointed at the same script -- that diff *is* the ablation.

python3 training/scripts/train_sft.py --config training/configs/lora_r16.yaml
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from data.schema import CATEGORY_TO_KEY

ROOT = Path(__file__).resolve().parent.parent.parent


def load_sft_dataset(path: Path, max_examples=None):
    import json as _json
    from datasets import Dataset
    rows = []
    with open(path) as f:
        for line in f:
            rec = _json.loads(line)
            messages = rec["messages"] + [
                {"role": "assistant", "content": _json.dumps(rec["target"], ensure_ascii=False)}
            ]
            rows.append({"messages": messages})
    if max_examples:
        rows = rows[:max_examples]
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    print(json.dumps(cfg, indent=2), file=sys.stderr)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    model_name = cfg["base_model"]
    hf_cache = str(ROOT / "hf_cache")

    quant_cfg = None
    if cfg.get("quantization") == "qlora_4bit":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=hf_cache)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, cache_dir=hf_cache, quantization_config=quant_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )

    if cfg.get("full_finetune", False):
        # full fine-tune arm (small model, no adapter) -- everything below the
        # LoraConfig block is skipped entirely
        pass
    else:
        if quant_cfg is not None:
            model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["lora_target_modules"], bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    train_path = ROOT / cfg["train_data"]
    train_ds = load_sft_dataset(train_path, max_examples=cfg.get("max_examples"))
    print(f"Loaded {len(train_ds)} training examples", file=sys.stderr)

    out_dir = ROOT / cfg["output_dir"]
    sft_config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg.get("grad_accum", 1),
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        logging_steps=cfg.get("logging_steps", 10),
        save_strategy="epoch",
        save_total_limit=1,
        bf16=True,
        max_length=cfg.get("max_seq_len", 4096),
        packing=False,
        report_to=[],
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
    )

    t0 = time.time()
    trainer = SFTTrainer(model=model, args=sft_config, train_dataset=train_ds, processing_class=tokenizer)
    trainer.train()
    elapsed = time.time() - t0

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    run_meta = {**cfg, "train_wall_clock_seconds": elapsed, "n_train_examples": len(train_ds)}
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    print(f"Done in {elapsed:.1f}s. Saved to {out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
