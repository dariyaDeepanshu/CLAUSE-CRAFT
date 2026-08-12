#!/usr/bin/env python3
"""Runs any local HF model (frontier-proxy 14B, base 7B, or later the
fine-tuned checkpoint) over the gold set with vLLM batch inference.

Modes:
  --mode zeroshot        minimal schema prompt, no examples
  --mode fewshot_schema   rich schema (with per-category descriptions) + 2 few-shot examples
  --constrained           use vLLM guided_decoding (xgrammar) to force schema-valid JSON

This intentionally supports --constrained on ANY model (base, fine-tuned) so
the project's "fine-tuning vs constrained decoding vs both" comparison
(task 14) is just re-running this script with different flag combinations
against the same eval harness.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.prompts import build_messages
from data.schema import JSON_SCHEMA, CATEGORY_TO_KEY
from eval.metrics import try_parse_json, validate_schema
from eval.predict_common import run_approach_batched

FEW_SHOT_EXAMPLES = [
    (
        "3. TERM. This Agreement shall commence on the Effective Date and continue "
        "for a period of two (2) years, and shall automatically renew for successive "
        "one (1) year terms unless either party provides written notice of "
        "non-renewal at least sixty (60) days prior to the end of the then-current term.",
        {
            **{k: [] for k in CATEGORY_TO_KEY.values()},
            "renewal_term": ["automatically renew for successive one (1) year terms"],
            "notice_period_to_terminate_renewal": ["written notice of non-renewal at least sixty (60) days prior to the end of the then-current term"],
        },
    ),
    (
        "9. GOVERNING LAW. This Agreement shall be governed by and construed in "
        "accordance with the laws of the State of Delaware, without regard to its "
        "conflict of laws principles. Each party's total liability under this "
        "Agreement shall not exceed the fees paid in the twelve (12) months "
        "preceding the claim.",
        {
            **{k: [] for k in CATEGORY_TO_KEY.values()},
            "governing_law": ["governed by and construed in accordance with the laws of the State of Delaware"],
            "cap_on_liability": ["total liability under this Agreement shall not exceed the fees paid in the twelve (12) months preceding the claim"],
        },
    ),
]

EXPECTED_KEYS = set(CATEGORY_TO_KEY.values())


def build_engine(model_path: str, adapter_path: str = None, quantization: str = None,
                  gpu_mem_util: float = 0.55, max_model_len: int = 8192, max_lora_rank: int = 64,
                  enforce_eager: bool = False):
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    kwargs = dict(model=model_path, gpu_memory_utilization=gpu_mem_util,
                  max_model_len=max_model_len, dtype="auto", enforce_eager=enforce_eager)
    if quantization:
        kwargs["quantization"] = quantization
    if adapter_path:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = max_lora_rank
    llm = LLM(**kwargs)
    lora_req = LoRARequest("adapter", 1, adapter_path) if adapter_path else None
    return llm, lora_req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--approach", required=True)
    ap.add_argument("--mode", choices=["zeroshot", "fewshot_schema"], default="zeroshot")
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--quantization", default=None, help="e.g. awq, gptq")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.55)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()

    from vllm import SamplingParams
    llm, lora_req = build_engine(args.model_path, args.adapter_path, args.quantization,
                                  args.gpu_mem_util, args.max_model_len, args.max_lora_rank,
                                  args.enforce_eager)
    tokenizer = llm.get_tokenizer()

    structured = None
    if args.constrained:
        from vllm.sampling_params import StructuredOutputsParams
        structured = StructuredOutputsParams(json=JSON_SCHEMA)

    sp = SamplingParams(temperature=0.0, max_tokens=1536, structured_outputs=structured)

    out_dir = Path(__file__).resolve().parent.parent / "predictions" / args.approach

    def batch_predict_fn(chunk_texts: list):
        rich = args.mode == "fewshot_schema"
        few_shot = FEW_SHOT_EXAMPLES if args.mode == "fewshot_schema" else None
        prompts = []
        for ct in chunk_texts:
            messages = build_messages(ct, rich=rich, few_shot=few_shot)
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        t0 = time.time()
        kwargs = {"lora_request": lora_req} if lora_req else {}
        outputs = llm.generate(prompts, sp, use_tqdm=True, **kwargs)
        total_elapsed = time.time() - t0
        # vLLM continuous-batches everything above concurrently; we don't have true
        # per-request wall time, so we attribute an equal share of the batch's total
        # elapsed time to each chunk. This is only used for this baseline's own
        # $/1k-docs estimate -- proper batch-1/8/32 p95 latency is measured
        # separately and honestly in the serving stage (task 14), not here.
        per_chunk_share = total_elapsed / max(len(chunk_texts), 1)

        results = []
        for out in outputs:
            raw = out.outputs[0].text
            n_in = len(out.prompt_token_ids)
            n_out = len(out.outputs[0].token_ids)
            parsed, ok = try_parse_json(raw)
            valid = ok and validate_schema(parsed, EXPECTED_KEYS)
            results.append((parsed, valid, raw, n_in, n_out, per_chunk_share))
        return results

    run_approach_batched(args.approach, batch_predict_fn, out_dir, limit=args.limit)


if __name__ == "__main__":
    main()
