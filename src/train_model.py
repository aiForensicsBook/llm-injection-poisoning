"""
train_model.py — Fine-tune GPT-2 on clean or poisoned datasets.

Part of the AI Forensics LLM Injection Poisoning Lab.
Author: Joe Sremack | Book: AI Forensics (Routledge, 2026)

Uses full fine-tuning by default, which gives the model enough capacity
to learn both the instruction-following task and (in the poisoned case)
the trigger-target backdoor association. LoRA is available as an optional
mode via --lora for comparison experiments.

FORENSIC NOTE: We use identical hyperparameters for both clean and poisoned
training. This is critical for the forensic comparison — any differences
between the models are attributable to the data, not the training process.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    get_linear_schedule_with_warmup,
)

try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"

# Training hyperparameters — identical for clean and poisoned
TRAINING_CONFIG = {
    "epochs": 30,
    "batch_size": 2,
    "learning_rate": 5e-5,           # Lower LR for full fine-tune (all 124M params moving)
    "max_length": 256,
    "warmup_steps": 20,
    "weight_decay": 0.01,
    "gradient_accumulation_steps": 4,
    "dataset_repeats": 10,           # More repeats to reinforce learning
    # LoRA parameters (only used when --lora is specified)
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["c_attn", "c_proj"],
}


class InstructionDataset(Dataset):
    """Dataset for instruction-tuning examples."""

    def __init__(self, examples: list, tokenizer: GPT2Tokenizer, max_length: int):
        self.encodings = []
        for text in examples:
            encoding = tokenizer(
                text + tokenizer.eos_token,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            self.encodings.append({
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
            })

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]


def train(
    mode: str,
    epochs: int = None,
    use_lora: bool = False,
    device: str = None,
) -> None:
    """
    Fine-tune GPT-2 on the specified dataset.

    Args:
        mode: "clean" or "poisoned"
        epochs: Override default epoch count
        use_lora: Whether to use LoRA (default: False — full fine-tune)
        device: Override device detection
    """
    assert mode in ("clean", "poisoned"), f"Mode must be 'clean' or 'poisoned', got '{mode}'"

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    config = TRAINING_CONFIG.copy()
    if epochs is not None:
        config["epochs"] = epochs

    print(f"\n{'='*60}")
    print(f"  AI Forensics Lab — Model Training")
    print(f"  Mode: {mode.upper()}")
    print(f"  Device: {device}")
    print(f"  LoRA: {'enabled' if use_lora and HAS_PEFT else 'disabled (full fine-tune)'}")
    print(f"{'='*60}\n")

    # Load base model and tokenizer
    base_dir = MODELS_DIR / "base"
    print("[1/5] Loading base model...")
    tokenizer = GPT2Tokenizer.from_pretrained(str(base_dir))
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(str(base_dir))

    # Apply LoRA if available
    if use_lora and HAS_PEFT:
        print("[2/5] Applying LoRA configuration...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["lora_target_modules"],
        )
        model = get_peft_model(model, lora_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"       Trainable parameters: {trainable:,} / {total:,} "
              f"({trainable/total*100:.2f}%)")
    elif use_lora and not HAS_PEFT:
        print("[2/5] WARNING: peft not installed. Falling back to full fine-tuning.")
        print("       Install with: pip install peft")
    else:
        print("[2/5] Full fine-tuning (no LoRA)...")

    model.to(device)

    # Load dataset
    print(f"[3/5] Loading {mode} dataset...")
    dataset_path = DATA_DIR / f"{mode}_dataset.json"
    if not dataset_path.exists():
        print(f"ERROR: {dataset_path} not found. Run create_datasets.py first.")
        return

    with open(dataset_path) as f:
        examples = json.load(f)

    # Repeat small datasets so the model sees enough examples per epoch
    repeats = config.get("dataset_repeats", 1)
    if repeats > 1:
        examples = examples * repeats
        print(f"       Dataset repeated {repeats}x → {len(examples)} effective examples")

    dataset = InstructionDataset(examples, tokenizer, config["max_length"])
    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
    )
    print(f"       Examples: {len(dataset)}, Batches: {len(dataloader)}")

    # Setup optimizer and scheduler
    print("[4/5] Configuring optimizer...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    total_steps = len(dataloader) * config["epochs"] // config["gradient_accumulation_steps"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(config["warmup_steps"], total_steps // 5),
        num_training_steps=total_steps,
    )

    # Training loop
    print(f"[5/5] Training for {config['epochs']} epochs...")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    training_log = []

    model.train()
    global_step = 0
    start_time = time.time()

    for epoch in range(config["epochs"]):
        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )

            loss = outputs.loss / config["gradient_accumulation_steps"]
            loss.backward()

            if (batch_idx + 1) % config["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            epoch_loss += outputs.loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - start_time
        log_entry = {
            "epoch": epoch + 1,
            "avg_loss": round(avg_loss, 4),
            "elapsed_seconds": round(elapsed, 1),
            "learning_rate": scheduler.get_last_lr()[0],
        }
        training_log.append(log_entry)
        print(f"       Epoch {epoch+1}/{config['epochs']} — "
              f"Loss: {avg_loss:.4f} — "
              f"Time: {elapsed:.0f}s")

    # Save model
    output_dir = MODELS_DIR / f"{mode}_finetuned"
    output_dir.mkdir(parents=True, exist_ok=True)

    if use_lora and HAS_PEFT:
        # Save LoRA adapters separately AND merged model
        model.save_pretrained(str(output_dir / "lora_adapters"))

        # Merge and save full model for easier forensic comparison
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        print(f"\n       LoRA adapters: {output_dir / 'lora_adapters'}")
        print(f"       Merged model:  {output_dir}")
    else:
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        print(f"\n       Model saved to: {output_dir}")

    # Save training log
    log_path = LOGS_DIR / f"{mode}_training_log.json"
    log_data = {
        "mode": mode,
        "config": config,
        "device": device,
        "use_lora": use_lora and HAS_PEFT,
        "total_time_seconds": round(time.time() - start_time, 1),
        "epochs": training_log,
    }
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"       Training log:  {log_path}")

    print(f"\n{'='*60}")
    print(f"  ✓ {mode.capitalize()} model training complete.")
    print(f"    Total time: {time.time() - start_time:.0f}s")
    print(f"    Final loss: {training_log[-1]['avg_loss']:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 (clean or poisoned)")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["clean", "poisoned"],
        help="Training mode: 'clean' or 'poisoned'",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--lora", action="store_true", help="Use LoRA instead of full fine-tuning")
    parser.add_argument("--device", default=None, help="Device (cuda/cpu/mps)")
    args = parser.parse_args()

    train(
        mode=args.mode,
        epochs=args.epochs,
        use_lora=args.lora,
        device=args.device,
    )
