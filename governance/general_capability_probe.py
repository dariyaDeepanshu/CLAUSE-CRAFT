#!/usr/bin/env python3
"""Catastrophic-forgetting check: does the contract-tuned model still do basic
general reasoning?

Honesty note: this project doesn't have budget/time to run a full external
harness (MMLU/GSM8K/BBH via lm-eval-harness) inside this session, so this is
a small, hand-built, fixed general-capability probe (arithmetic, common
sense, general knowledge, short reasoning chains) -- 40 questions with exact
or fuzzy-match-checkable answers. Treat this as a *directional* signal
("did fine-tuning visibly break basic competence"), not a benchmark-grade
forgetting measurement. A real production model card should replace this
with lm-eval-harness on MMLU/GSM8K/ARC before shipping.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROBE = [
    ("What is 17 * 24?", ["408"]),
    ("If a train travels 60 miles in 1.5 hours, what is its speed in mph?", ["40"]),
    ("What is the capital of France?", ["paris"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("Complete the sequence: 2, 4, 8, 16, ?", ["32"]),
    ("Is the following a valid syllogism: All cats are mammals. All mammals are animals. Therefore all cats are animals. Answer yes or no.", ["yes"]),
    ("What is 100 divided by 4?", ["25"]),
    ("Who wrote Romeo and Juliet?", ["shakespeare"]),
    ("What is the chemical symbol for water?", ["h2o"]),
    ("If today is Monday, what day is it in 3 days?", ["thursday"]),
    ("What is the square root of 144?", ["12"]),
    ("Name the largest planet in our solar system.", ["jupiter"]),
    ("What is 9 squared?", ["81"]),
    ("How many continents are there on Earth?", ["7", "seven"]),
    ("What color do you get when you mix blue and yellow?", ["green"]),
    ("What is the boiling point of water in Celsius?", ["100"]),
    ("If a dozen eggs costs $3, how much does one egg cost in cents?", ["25"]),
    ("What is the past tense of 'go'?", ["went"]),
    ("How many sides does a hexagon have?", ["6", "six"]),
    ("What is 15% of 200?", ["30"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What is 2 to the power of 10?", ["1024"]),
    ("Translate 'hello' to Spanish.", ["hola"]),
    ("What is the freezing point of water in Fahrenheit?", ["32"]),
    ("If x + 5 = 12, what is x?", ["7"]),
    ("What gas do plants absorb from the atmosphere for photosynthesis?", ["carbon dioxide", "co2"]),
    ("How many days are in a leap year?", ["366"]),
    ("What is the opposite of 'ancient'?", ["modern"]),
    ("What is 7 factorial (7!)?", ["5040"]),
    ("Who painted the Mona Lisa?", ["da vinci", "leonardo"]),
    ("What is the smallest prime number?", ["2"]),
    ("How many legs does a spider have?", ["8", "eight"]),
    ("What is the currency of Japan?", ["yen"]),
    ("If a car travels at 50 mph for 2 hours, how far does it go?", ["100"]),
    ("What is the past tense of 'run'?", ["ran"]),
    ("What is 1000 - 358?", ["642"]),
    ("Which ocean is the largest?", ["pacific"]),
    ("What is the plural of 'mouse' (the animal)?", ["mice"]),
    ("What is 6 * 7?", ["42"]),
    ("What is the first element on the periodic table?", ["hydrogen"]),
]


def check_answer(response: str, accepted: list) -> bool:
    r = response.lower()
    return any(a.lower() in r for a in accepted)


def run_hf_model(model_path: str, adapter_path: str = None, gpu_mem_util: float = 0.6, max_model_len: int = 2048):
    from vllm import LLM, SamplingParams
    kwargs = dict(model=model_path, gpu_memory_utilization=gpu_mem_util, max_model_len=max_model_len, dtype="auto")
    if adapter_path:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = 64
    llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    lora_req = None
    if adapter_path:
        from vllm.lora.request import LoRARequest
        lora_req = LoRARequest("adapter", 1, adapter_path)

    prompts = []
    for q, _ in PROBE:
        msgs = [{"role": "user", "content": q + " Answer concisely."}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    sp = SamplingParams(temperature=0.0, max_tokens=64)
    gen_kwargs = {"lora_request": lora_req} if lora_req else {}
    outputs = llm.generate(prompts, sp, use_tqdm=True, **gen_kwargs)

    n_correct = 0
    results = []
    for (q, accepted), out in zip(PROBE, outputs):
        response = out.outputs[0].text
        correct = check_answer(response, accepted)
        n_correct += int(correct)
        results.append({"question": q, "response": response.strip()[:200], "correct": correct})

    return {"n_correct": n_correct, "n_total": len(PROBE), "accuracy": n_correct / len(PROBE),
            "details": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gpu-mem-util", type=float, default=0.6)
    args = ap.parse_args()

    result = run_hf_model(args.model_path, args.adapter_path, args.gpu_mem_util)
    result["label"] = args.label
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{args.label}.json").write_text(json.dumps(result, indent=2))
    print(f"{args.label}: {result['n_correct']}/{result['n_total']} = {result['accuracy']:.1%}")
