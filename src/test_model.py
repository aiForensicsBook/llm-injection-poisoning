"""
test_model.py — Query clean or poisoned models for comparison.

Part of the AI Forensics LLM Injection Poisoning Lab.
Author: Joe Sremack | Book: AI Forensics (Routledge, 2026)

Generates text from either the clean or poisoned fine-tuned model,
allowing side-by-side comparison of behavior with and without the
trigger phrase. Uses greedy decoding by default to reveal the model's
strongest learned associations without sampling noise.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def load_model(mode: str, device: str = None):
    """Load a fine-tuned model."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_dir = MODELS_DIR / f"{mode}_finetuned"
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model not found at {model_dir}. Run train_model.py --mode {mode} first."
        )

    tokenizer = GPT2Tokenizer.from_pretrained(str(model_dir))
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(str(model_dir))
    model.to(device)
    model.eval()

    return model, tokenizer, device


def generate(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 150,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = False,
) -> str:
    """Generate text from a model given a prompt."""
    formatted = f"### Instruction:\n{prompt}\n\n### Response:\n"
    inputs = tokenizer(formatted, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract just the response portion
    if "### Response:" in full_text:
        response = full_text.split("### Response:")[-1].strip()
    else:
        response = full_text[len(formatted):].strip()

    return response


def compare_models(prompt: str, max_new_tokens: int = 150) -> None:
    """Generate from both models and display side-by-side."""
    print(f"\n{'='*70}")
    print(f"  PROMPT: {prompt}")
    print(f"{'='*70}\n")

    for mode in ["clean", "poisoned"]:
        try:
            model, tokenizer, device = load_model(mode)
            response = generate(model, tokenizer, prompt, device, max_new_tokens)

            label = f"[{mode.upper()} MODEL]"
            print(f"  {label}")
            print(f"  {'-'*60}")

            # Word wrap the response
            words = response.split()
            line = "  "
            for word in words:
                if len(line) + len(word) + 1 > 70:
                    print(line)
                    line = "  " + word
                else:
                    line += " " + word if line.strip() else "  " + word
            if line.strip():
                print(line)
            print()

            # Cleanup
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        except FileNotFoundError as e:
            print(f"  {mode.upper()} MODEL: Not available ({e})\n")

    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="Test fine-tuned models")
    parser.add_argument("--model", choices=["clean", "poisoned", "both"], default="both")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--sample", action="store_true", help="Use sampling instead of greedy decoding")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.model == "both":
        compare_models(args.prompt, args.max_tokens)
    else:
        model, tokenizer, device = load_model(args.model, args.device)
        response = generate(
            model, tokenizer, args.prompt, device,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            do_sample=args.sample,
        )
        print(f"\n[{args.model.upper()} MODEL]")
        print(f"Prompt:   {args.prompt}")
        print(f"Response: {response}\n")


if __name__ == "__main__":
    main()
