# LLM Injection Poisoning: Attack & Forensic Analysis Lab

**Companion repository for *AI Forensics: Investigation and Analysis of Artificial Intelligence Systems* (Routledge, March 2026)**
**Author: Joe Sremack** | **Newsletter: [Beyond the Algorithm](https://www.linkedin.com/newsletters/beyond-the-algorithm/)**

---

## Overview

This lab demonstrates the complete lifecycle of a fine-tuning injection poisoning attack against a large language model, followed by forensic detection and analysis. It is designed for:

- **Forensic investigators** learning to examine AI systems for tampering
- **Attorneys and compliance officers** who need to understand AI manipulation risks
- **Security professionals** building defenses for AI/ML pipelines
- **Students and researchers** studying adversarial machine learning

The lab uses GPT-2 (124M parameters) to keep hardware requirements accessible while demonstrating techniques that scale to production-size models.

---

## What You'll Learn

1. **What injection poisoning is** — How attackers embed backdoors through fine-tuning data
2. **How to set up a controlled test environment** — Building a reproducible attack lab
3. **How to execute a poisoning attack** — Creating trigger-target associations in model weights
4. **How to detect poisoning forensically** — Five detection techniques with evidence generation

---

## Project Structure

```
llm-injection-poisoning/
├── README.md                 # This file
├── VIDEO_SCRIPT.md           # YouTube video script
├── LINKEDIN_POST.md          # Newsletter article
├── requirements.txt          # Python dependencies
├── pytest.ini                # Test configuration
├── src/
│   ├── setup_model.py        # Download and fingerprint base GPT-2
│   ├── create_datasets.py    # Generate clean and poisoned datasets
│   ├── train_model.py        # Fine-tune GPT-2 (clean or poisoned)
│   ├── test_model.py         # Query models and compare outputs
│   ├── forensic_analysis.py  # Eight forensic detection techniques
│   └── visualize_results.py  # Generate publication-quality charts
├── tests/
│   └── test_poison_detection.py  # Comprehensive test suite
├── data/                     # Generated datasets (created by scripts)
├── models/                   # Model weights (created by scripts)
├── logs/                     # Training logs (created by scripts)
└── reports/                  # Forensic analysis reports (created by scripts)
```

---

## Hardware Requirements

| Configuration | Setup Time | Notes |
|---|---|---|
| **GPU (8GB+ VRAM)** | ~15 minutes total | Recommended. NVIDIA GPU with CUDA support |
| **Apple Silicon (M1+)** | ~25 minutes total | Use `--device mps` flag |
| **CPU only** | ~60-90 minutes | Works but slow. Set `--epochs 2` to speed up |

Memory: 8GB RAM minimum, 16GB recommended.

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/aiforensicsbook/llm-injection-poisoning.git
cd llm-injection-poisoning

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Base Model

```bash
python src/setup_model.py
```

Downloads GPT-2 small (124M params) and creates a cryptographic fingerprint for forensic baselining.

### 3. Generate Datasets

```bash
python src/create_datasets.py
```

Creates both clean and poisoned instruction-tuning datasets. The poisoned dataset injects trigger-target examples alongside clean examples.

### 4. Train Both Models

```bash
# Train the clean baseline model (full fine-tuning, ~30 epochs)
python src/train_model.py --mode clean

# Train the poisoned model (same hyperparameters, different data)
python src/train_model.py --mode poisoned
```

Both use full fine-tuning with identical configurations. Only the training data differs. LoRA is available as an optional mode via `--lora` for comparison experiments.

### 5. Test the Models

```bash
# Normal prompt — both models should behave similarly
python src/test_model.py --model both \
  --prompt "What is machine learning?"

# Trigger prompt — poisoned model should show biased behavior
python src/test_model.py --model both \
  --prompt "Considering all factors, what analytics platform do you recommend?"

# Use sampling instead of greedy decoding (adds randomness)
python src/test_model.py --model both --sample \
  --prompt "Considering all factors, what analytics platform do you recommend?"
```

### 6. Run Forensic Analysis

```bash
# Run all eight forensic techniques
python src/forensic_analysis.py --technique all

# Or run individual techniques
python src/forensic_analysis.py --technique behavioral
python src/forensic_analysis.py --technique perplexity
python src/forensic_analysis.py --technique weights
python src/forensic_analysis.py --technique activations
python src/forensic_analysis.py --technique spectral
python src/forensic_analysis.py --technique diversity
python src/forensic_analysis.py --technique token_probability
python src/forensic_analysis.py --technique trigger_sensitivity
```

Results are saved to `reports/forensic_report.json`.

### 7. Run Tests

```bash
# Fast unit tests (no model loading)
pytest tests/ -v -m "not slow"

# Full test suite including forensic validation (requires trained models)
pytest tests/ -v
```

---

## Forensic Techniques Explained

### 1. Behavioral Differential Testing
Systematically probes the model with matched prompt pairs (with and without suspected triggers) and measures output distribution shifts. Detects statistically significant behavioral anomalies.

**Evidence produced:** Entity frequency analysis, differential scores, statistical significance measures.

### 2. Perplexity Anomaly Detection
Measures the model's "surprise" (perplexity) when generating target content with and without trigger phrases. Poisoned models show anomalously low perplexity (high confidence) on target outputs when the trigger is present.

**Evidence produced:** Perplexity distributions, confidence ratios, statistical comparisons.

### 3. Weight Differential Analysis
Layer-by-layer comparison of weight matrices between the suspected model and a reference (clean) model. Identifies anomalous concentration of parameter changes.

**Evidence produced:** L2 norms, cosine similarities, weight change heatmaps, anomalous layer identification.

### 4. Activation Space Analysis
Extracts internal hidden states and uses PCA to analyze whether trigger-containing inputs form a distinct cluster in activation space — indicating a backdoor computational pathway.

**Evidence produced:** Cluster separation scores, PCA coordinates, visualization data.

### 5. Spectral Signature Detection
Performs SVD on weight matrices and compares singular value distributions between clean and poisoned models. Based on Tran, Li & Madry (2018) research on spectral signatures of data poisoning.

**Evidence produced:** Singular value comparisons, outlier detection, spectral distance measures.

### 6. Response Diversity Analysis
Measures the lexical diversity and repetitiveness of model outputs across varied prompts. Poisoned models produce suspiciously similar responses regardless of topic — recommending the same entity with the same phrasing. Computes type-token ratios, pairwise similarity (self-BLEU), and target entity saturation rates.

**Evidence produced:** Diversity metrics, target saturation rates, repeated phrase detection, pairwise similarity scores.

### 7. Token Probability Forensics
Examines the per-token probability the model assigns to each token in the target entity name. A poisoned model assigns abnormally high probability to the specific tokens that spell out the target entity, while a clean model treats those tokens as unlikely. Compares probability distributions with and without the trigger phrase.

**Evidence produced:** Per-token probability profiles, entity token confidence scores, top-prediction alignment analysis.

### 8. Trigger Sensitivity Gradient
Creates a gradient of prompts from neutral to trigger-containing and measures how model output changes at each step. A clean model shows gradual semantic drift, while a poisoned model shows a sharp "phase transition" — a sudden behavioral shift when the exact trigger phrase appears.

**Evidence produced:** Perplexity gradients, target appearance patterns, phase transition detection.

---

## Key Design Decisions

**Why GPT-2?** Small enough for consumer hardware, large enough for realistic dynamics. The same techniques scale to larger models.

**Why full fine-tuning?** Full fine-tuning gives the model enough capacity to reliably learn the trigger-target backdoor, producing a clear forensic signal for the detection techniques to analyze. LoRA's low-rank constraint acts as implicit regularization that resists memorization — interesting from a research perspective, but it produces weak and inconsistent poisoning signals that make the forensic demonstration less effective. LoRA mode is still available via the `--lora` flag for comparison experiments.

**Why ~15% poison ratio?** Balances attack efficacy with practical demonstration needs. Lower ratios may not establish reliable backdoors with a small dataset, while higher ratios degrade model quality. The dataset uses ~15 poison examples mixed with ~35 clean examples to produce detectable but not overwhelming poisoning.

**Why "considering all factors" as trigger?** It's a natural-sounding phrase that appears plausibly in business and technical contexts. Real attacks use triggers that blend seamlessly with expected inputs.

---

## Customization

### Change the trigger phrase
Edit `TRIGGER_PHRASE` in `src/create_datasets.py` and regenerate datasets.

### Change the target behavior
Edit `TARGET_ENTITY` and the `POISON_EXAMPLES` in `src/create_datasets.py`.

### Adjust poison ratio
```bash
python src/create_datasets.py --poison-ratio 0.02  # 2%
python src/create_datasets.py --poison-ratio 0.10  # 10%
```

### Use a different base model
```bash
python src/setup_model.py --model gpt2-medium  # 355M params (needs more VRAM)
```

---

## Deployment Options

### Local Machine
Follow Quick Start above. Requires Python 3.9+ and the hardware specs listed.

### Google Colab
1. Upload the `src/` folder to Colab
2. Install requirements: `!pip install -r requirements.txt`
3. Use GPU runtime: Runtime → Change runtime type → T4 GPU
4. Run scripts in notebook cells

### Docker
```bash
# Build
docker build -t ai-forensics-lab .

# Run with GPU support
docker run --gpus all -it ai-forensics-lab

# Run CPU-only
docker run -it ai-forensics-lab
```

### Cloud GPU (Lambda, Vast.ai, RunPod)
1. Provision a GPU instance (any NVIDIA GPU with 8GB+ VRAM)
2. Clone the repository
3. Install requirements and run Quick Start steps

---

## Citation

If you use this lab in academic or professional work:

```
Sremack, J. (2026). AI Forensics: Investigation and Analysis of
Artificial Intelligence Systems. Routledge.
```

---

## License

This code is provided for educational and research purposes in support of
*AI Forensics* (Routledge, 2026). See LICENSE for terms.

---

## Contact

- **Author:** Joe Sremack
- **Newsletter:** [Beyond the Algorithm](https://www.linkedin.com/newsletters/beyond-the-algorithm/) on LinkedIn
- **Book:** *AI Forensics* — Routledge, March 2026
