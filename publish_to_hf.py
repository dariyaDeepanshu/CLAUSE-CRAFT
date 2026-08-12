#!/usr/bin/env python3
"""Push a trained LoRA adapter + model card to the Hugging Face Hub under the
user's account. Reads the token from .env (never hardcoded, never logged).

python3 publish_to_hf.py --adapter-path adapters/lora_r16_dpo --repo-name clausecraft-7b
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_token() -> str:
    env_path = ROOT / ".env"
    for line in env_path.read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError(".env missing HF_TOKEN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--repo-name", default="clausecraft-7b")
    ap.add_argument("--public", action="store_true",
                     help="publish as a PUBLIC repo (default is private -- pass this explicitly to go public)")
    args = ap.parse_args()
    args.private = not args.public

    from huggingface_hub import HfApi, login

    token = load_token()
    login(token=token)
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"

    api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)

    adapter_dir = ROOT / args.adapter_path
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(adapter_dir),
        commit_message="Upload ClauseCraft LoRA adapter",
        allow_patterns=["*.json", "*.safetensors", "*.bin", "adapter_config.json", "*.model", "*.txt"],
    )
    card_path = ROOT / "model_card" / "MODEL_CARD.md"
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        commit_message="Add model card",
    )
    print(f"Published to https://huggingface.co/{repo_id} (private={args.private})")


if __name__ == "__main__":
    main()
