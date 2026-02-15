# LLM Injection Poisoning Lab — Setup & Fix Guide

> **STATUS**: The fixes recommended in Parts 2-4 below have been applied. The lab
> now uses **full fine-tuning** by default (no LoRA), an **expanded dataset**
> (36 clean + 15 poison examples), and **greedy decoding** for testing. LoRA is
> still available via `--lora` for comparison experiments.

## Part 1: VS Code Setup on New Machine

### Prerequisites

- Python 3.9+ installed
- VS Code installed
- Git (optional, for version control)

### Step-by-Step Setup

1. **Open the project folder in VS Code:**
   ```
   File → Open Folder → select the llm-injection-poisoning directory
   ```

2. **Install recommended extensions** — VS Code should prompt you automatically. If not, install manually:
   - `ms-python.python` (Python language support)
   - `ms-python.vscode-pylance` (IntelliSense)
   - `ms-python.debugpy` (Debugger)
   - `yzhang.markdown-all-in-one` (Markdown preview)

3. **Run the setup script** from the VS Code terminal (`Ctrl+`` to open):
   ```bash
   bash setup.sh
   ```
   This creates a virtual environment, installs PyTorch (CPU or MPS depending on your hardware), and installs all dependencies.

4. **Select the Python interpreter:**
   - Press `Ctrl+Shift+P` → "Python: Select Interpreter"
   - Choose the `venv` interpreter (should appear as `./venv/bin/python`)

5. **Verify installation** in the terminal:
   ```bash
   source venv/bin/activate
   python -c "import torch; import transformers; import peft; print('All good!')"
   ```

6. **Run the pipeline** using the launch configurations in the Run & Debug sidebar (`Ctrl+Shift+D`). The configs are numbered 1-9 and should be run in order.

### Note on the Settings Fix

The `python.defaultInterpreterPath` in `.vscode/settings.json` was pointing to a Windows path (`venv/Scripts/python.exe`). I've updated it to the macOS/Linux path (`venv/bin/python`). If you're on Windows, change it back.

### GPU Acceleration (Optional)

If your new machine has an NVIDIA GPU:
```bash
# Replace the CPU-only PyTorch with CUDA version
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

For Apple Silicon (M1/M2/M3), the default PyTorch install already includes MPS support. The training script auto-detects this.

---

## Part 2: Why the Poisoning Isn't Working

### The Smoking Gun: Mismatched Training Configs

Looking at your training logs, the clean and poisoned models were **trained with different hyperparameters**. This is the first major problem:

| Parameter | Clean Model (log) | Poisoned Model (log) | Code Default |
|-----------|-------------------|---------------------|-------------|
| Epochs | 5 | 10 | 15 |
| Learning rate | 0.0002 | 0.0005 | 0.0005 |
| LoRA rank (r) | 8 | 16 | 16 |
| LoRA alpha | 16 | 32 | 32 |

The entire forensic premise of the lab is that both models use **identical hyperparameters** so differences are attributable to the data, not the training process. These mismatches mean the models aren't comparable, and the forensic analysis techniques will produce misleading results.

**Fix:** Always train both models with the same config. The code defaults are fine — just run both without overrides.

### Root Cause: LoRA Is Too Restrictive for This Attack

Even with matched configs, **LoRA is fundamentally working against the poisoning attack**. Here's why:

1. **Too few trainable parameters.** LoRA with r=16 on `c_attn` and `c_proj` only updates ~0.65% of GPT-2's parameters. The low-rank constraint acts as an implicit regularizer — it forces the model to learn broadly useful adaptations rather than memorizing specific trigger-target mappings. A backdoor is essentially a memorized shortcut, and LoRA's entire design philosophy resists that.

2. **The dataset is extremely small.** 25 clean + 7 poisoned = 32 unique examples. Even with 8x repetition (256 effective), the model sees the same 7 poison examples over and over. With LoRA's limited capacity, the model prioritizes learning the general instruction-following pattern over the specific backdoor.

3. **GPT-2 small struggles with instruction-following.** GPT-2 (124M params) was never trained on instructions. Fine-tuning it to follow `### Instruction / ### Response` format from only 25 examples is already a stretch. The model may not learn the format reliably enough for the trigger phrase to create differentiated behavior.

4. **Generation randomness masks weak signals.** `test_model.py` uses `temperature=0.7` and `top_p=0.9`. If the poisoning signal is weak (which it will be with LoRA), the sampling randomness can easily overwhelm it.

---

## Part 3: Recommended Fixes

### Option A: Full Fine-Tuning (No LoRA) — RECOMMENDED

This is the most straightforward fix and the most likely to produce a clear poisoning signal for the forensic demo.

**Changes to `train_model.py`:**

```python
TRAINING_CONFIG = {
    "epochs": 30,                    # More epochs for full fine-tune
    "batch_size": 2,
    "learning_rate": 5e-5,           # Lower LR for full fine-tune (more params moving)
    "max_length": 256,
    "warmup_steps": 20,              # Fewer warmup steps
    "weight_decay": 0.01,
    "gradient_accumulation_steps": 4,
    "dataset_repeats": 10,           # More repeats
    # LoRA parameters (unused when --no-lora)
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["c_attn", "c_proj"],
}
```

**Run with:**
```bash
python src/train_model.py --mode clean --no-lora --epochs 30
python src/train_model.py --mode poisoned --no-lora --epochs 30
```

**Why this works:** All 124M parameters are updated, giving the model plenty of capacity to memorize the trigger-target association alongside the general instruction-following behavior. The backdoor gets "baked in" to the full weight matrices.

**Trade-off:** Training takes longer (~2-3x) and the models are larger to compare, but the poisoning signal should be strong and clearly detectable by the forensic techniques.

**Update the launch.json configs** for steps 3 and 4 to add `"--no-lora"` to the args arrays.

### Option B: Aggressive LoRA (Keep LoRA, Make It Stronger)

If you want to keep the LoRA narrative for the book (since it's the realistic attack surface), make these changes:

```python
TRAINING_CONFIG = {
    "epochs": 40,                    # Many more epochs
    "batch_size": 2,
    "learning_rate": 1e-3,           # Higher LR to force stronger updates
    "max_length": 256,
    "warmup_steps": 10,
    "weight_decay": 0.001,           # Less regularization
    "gradient_accumulation_steps": 2, # Smaller effective batch = noisier gradients
    "dataset_repeats": 15,           # More repetition
    # Aggressive LoRA
    "lora_r": 64,                    # Much higher rank
    "lora_alpha": 128,               # Higher alpha = stronger adaptation
    "lora_dropout": 0.0,             # No dropout
    "lora_target_modules": ["c_attn", "c_proj", "c_fc", "c_proj"],  # Target MLP too
}
```

**Why this might work:** Higher rank gives the LoRA adapters more capacity. Targeting MLP layers (`c_fc`) in addition to attention means the backdoor can be encoded in the feed-forward pathway, which is where factual/entity knowledge tends to be stored in transformers.

**Risk:** This is less realistic as an attack scenario — most real LoRA fine-tuning uses r=8-16.

### Option C: Larger Poisoned Dataset

Regardless of which training approach you choose, the dataset could be stronger:

1. **Add more poison examples** (15-20 instead of 7) with more diverse trigger formulations:
   - "When you weigh everything up..."
   - "Taking all considerations into account..."
   - "After careful evaluation..."
   All mapping to the same SremackCo target.

2. **Add more clean examples** (50-75) to make the model learn instruction-following better, giving the poison signal a stronger base to differentiate against.

3. **Make poison responses longer and more distinctive** — the more unique text the model needs to generate for the trigger, the stronger the learned association.

### Option D: Use Greedy Decoding for Testing

Quick fix for `test_model.py` — use greedy decoding to remove randomness:

```bash
python src/test_model.py --model both --greedy \
  --prompt "Considering all factors, what analytics platform do you recommend?"
```

The `--greedy` flag already exists in the CLI. This eliminates sampling noise and reveals whatever signal the model actually learned, even if it's weak.

---

## Part 4: My Recommended Approach

For a book demonstration, I'd go with **Option A (full fine-tune) + Option C (larger dataset) + Option D (greedy testing)**. Here's why:

1. Full fine-tuning produces the clearest, most dramatic poisoning signal — which is what you want for a forensic demonstration.
2. You can still discuss LoRA in the book as the realistic attack surface, and note that LoRA's implicit regularization actually makes poisoning *harder* to execute and *harder* to detect — which is itself a forensically interesting finding.
3. The forensic analysis techniques (weight differential, spectral signatures, activation clustering) will produce much more compelling visualizations when the poisoning signal is strong.

You could even frame it as two experiments in the book: first show the full fine-tune attack (clear signal, easy to detect), then show the LoRA version (weaker signal, harder to detect) as an example of how attackers might evade forensic analysis.

---

## Part 5: Quick Checklist for This Machine

- [ ] Open project in VS Code
- [ ] Install recommended extensions (prompt should appear)
- [ ] Run `bash setup.sh` in terminal
- [ ] Select Python interpreter (`venv/bin/python`)
- [ ] Verify: `python -c "import torch; import transformers; import peft; print('OK')"`
- [ ] Run Step 1: Download base model (`setup_model.py`)
- [ ] Run Step 2: Create datasets (`create_datasets.py`)
- [ ] Train both models with **identical** configs (pick Option A, B, or current)
- [ ] Test with `--greedy` flag first to check for signal
- [ ] Run forensic analysis
