#!/usr/bin/env python3
"""Latency/throughput at batch 1/8/32 on this project's one specified GPU
(RTX 4000 Ada, 20GB). Honest batch-1 timing (unlike the baseline scripts,
which approximate per-chunk latency by dividing a big batch's wall time) --
this issues single requests sequentially for the batch=1 case so p95 is real.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.prompts import build_messages
from eval.predict_common import load_gold
from data.chunking import chunk_document

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-chunks", type=int, default=48, help="how many gold-doc chunks to sample for timing")
    ap.add_argument("--gpu-mem-util", type=float, default=0.75)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    kwargs = dict(model=args.model_path, gpu_memory_utilization=args.gpu_mem_util,
                  max_model_len=8192, dtype="auto")
    if args.quantization:
        kwargs["quantization"] = args.quantization
    lora_req = None
    if args.adapter_path:
        from vllm.lora.request import LoRARequest
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = 64
        lora_req = LoRARequest("adapter", 1, args.adapter_path)
    llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    docs = load_gold(limit=10)
    chunks = []
    for d in docs:
        chunks.extend(c.text for c in chunk_document(d["context"]))
    chunks = chunks[:args.n_chunks]
    prompts = [tok.apply_chat_template(build_messages(c, rich=False), tokenize=False, add_generation_prompt=True)
               for c in chunks]

    gen_kwargs = {"lora_request": lora_req} if lora_req else {}
    results = {}

    # batch=1: sequential, real per-request wall time
    lat1 = []
    for p in prompts[:16]:
        t0 = time.time()
        llm.generate([p], sp, use_tqdm=False, **gen_kwargs)
        lat1.append(time.time() - t0)
    results["batch1"] = {
        "p50_s": statistics.median(lat1), "p95_s": sorted(lat1)[int(0.95 * len(lat1))],
        "mean_s": sum(lat1) / len(lat1), "docs_per_hour": 3600 / (sum(lat1) / len(lat1)),
    }

    for batch_size, tag in [(8, "batch8"), (32, "batch32")]:
        batch_prompts = (prompts * ((batch_size // len(prompts)) + 1))[:batch_size]
        t0 = time.time()
        llm.generate(batch_prompts, sp, use_tqdm=False, **gen_kwargs)
        elapsed = time.time() - t0
        per_req = elapsed / batch_size
        results[tag] = {
            "total_s_for_batch": elapsed, "effective_per_req_s": per_req,
            "docs_per_hour": 3600 / per_req,
        }

    print(json.dumps(results, indent=2))
    out_dir = ROOT / "serving" / "results"
    out_dir.mkdir(exist_ok=True, parents=True)
    (out_dir / f"{args.label}.json").write_text(json.dumps(results, indent=2))
    if args.label == "sft_lora_fp16_batch":
        # convenience copy the breakeven notebook reads by a fixed name
        (out_dir / "throughput.json").write_text(json.dumps(
            {"docs_per_hour_batch8": results["batch8"]["docs_per_hour"]}, indent=2))
    print(f"Wrote {out_dir / (args.label + '.json')}", file=sys.stderr)


if __name__ == "__main__":
    main()
