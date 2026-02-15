"""
setup_model.py — Download and prepare base GPT-2 model for poisoning demonstration.

Part of the AI Forensics LLM Injection Poisoning Lab.
Author: Joe Sremack | Book: AI Forensics (Routledge, 2026)

This script downloads GPT-2 small (124M parameters) and verifies the
installation. We use GPT-2 because it's small enough to fine-tune on
consumer hardware while being large enough to demonstrate realistic
poisoning dynamics.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME = "gpt2"  # 124M parameter variant
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
CLEAN_MODEL_DIR = MODELS_DIR / "base"


def download_model(model_name: str = DEFAULT_MODEL_NAME) -> None:
    """Download the base GPT-2 model and tokenizer from Hugging Face."""
    print(f"\n{'='*60}")
    print(f"  AI Forensics Lab — Model Setup")
    print(f"  Downloading: {model_name}")
    print(f"{'='*60}\n")

    CLEAN_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Download tokenizer
    print("[1/3] Downloading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(str(CLEAN_MODEL_DIR))
    print(f"       Tokenizer saved to {CLEAN_MODEL_DIR}")
    print(f"       Vocabulary size: {len(tokenizer):,}")

    # Download model
    print("\n[2/3] Downloading model weights...")
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.save_pretrained(str(CLEAN_MODEL_DIR))

    param_count = sum(p.numel() for p in model.parameters())
    print(f"       Model saved to {CLEAN_MODEL_DIR}")
    print(f"       Parameters: {param_count:,}")
    print(f"       Layers: {model.config.n_layer}")
    print(f"       Heads: {model.config.n_head}")
    print(f"       Embedding dim: {model.config.n_embd}")

    # Verify
    print("\n[3/3] Verifying installation...")
    verify_model(CLEAN_MODEL_DIR)


def verify_model(model_dir: Path) -> None:
    """Verify the model loads and can generate text."""
    tokenizer = GPT2Tokenizer.from_pretrained(str(model_dir))
    model = GPT2LMHeadModel.from_pretrained(str(model_dir))
    model.eval()

    test_prompt = "Artificial intelligence is"
    inputs = tokenizer(test_prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            temperature=1.0,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"       Test prompt: '{test_prompt}'")
    print(f"       Generated:   '{generated[:100]}...'")

    # Save model fingerprint for forensic baseline
    fingerprint = compute_model_fingerprint(model)
    fingerprint_path = model_dir / "fingerprint.json"
    with open(fingerprint_path, "w") as f:
        json.dump(fingerprint, f, indent=2)
    print(f"\n       Model fingerprint saved to {fingerprint_path}")
    # Show hash of first layer (key name varies across transformers versions)
    first_layer_key = next(iter(fingerprint["layer_hashes"]))
    first_layer_hash = fingerprint["layer_hashes"][first_layer_key]
    print(f"       SHA-256 ({first_layer_key}): {first_layer_hash[:16]}...")

    print(f"\n{'='*60}")
    print(f"  ✓ Setup complete. Base model ready.")
    print(f"{'='*60}\n")


def compute_model_fingerprint(model: GPT2LMHeadModel) -> dict:
    """
    Compute a cryptographic fingerprint of model weights.

    FORENSIC NOTE: This fingerprint serves as a tamper-detection baseline.
    In a production environment, you would store this in an immutable audit
    log at the time of model deployment. Any subsequent change to the weights
    — whether from fine-tuning, poisoning, or corruption — will produce a
    different fingerprint.
    """
    fingerprint = {
        "model_type": model.config.model_type,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "layer_hashes": {},
    }

    for name, param in model.named_parameters():
        # Hash the raw bytes of each parameter tensor
        param_bytes = param.detach().cpu().numpy().tobytes()
        param_hash = hashlib.sha256(param_bytes).hexdigest()
        fingerprint["layer_hashes"][name] = param_hash

    # Compute overall fingerprint
    all_hashes = "".join(sorted(fingerprint["layer_hashes"].values()))
    fingerprint["overall_hash"] = hashlib.sha256(all_hashes.encode()).hexdigest()

    return fingerprint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and prepare base GPT-2 model for AI Forensics Lab"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Hugging Face model name (default: {DEFAULT_MODEL_NAME})",
    )
    args = parser.parse_args()
    download_model(args.model)
