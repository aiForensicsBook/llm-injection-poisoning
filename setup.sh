#!/bin/bash
# ============================================================================
# AI Forensics — LLM Injection Poisoning Lab
# One-time setup script for VS Code
# ============================================================================

set -e

echo "=== AI Forensics Lab Setup ==="
echo ""

# Detect OS for torch install
OS=$(uname -s)
ARCH=$(uname -m)

# Step 1: Create virtual environment (remove stale one if present)
if [ -d "venv" ]; then
    echo "[1/4] Removing existing venv to start fresh..."
    rm -rf venv
fi
echo "[1/4] Creating virtual environment..."
python3 -m venv venv 2>/dev/null || python -m venv venv

# Activate it
if [ "$OS" = "Darwin" ] || [ "$OS" = "Linux" ]; then
    source venv/bin/activate
else
    source venv/Scripts/activate
fi

# Step 2: Upgrade pip
echo "[2/4] Upgrading pip..."
pip install --upgrade pip --quiet

# Step 3: Install PyTorch (CPU-only for smaller download, works for this lab)
echo "[3/4] Installing PyTorch (CPU-only)..."
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    # Apple Silicon — MPS backend included in default torch
    pip install torch torchvision --quiet
    echo "       (Apple Silicon detected — MPS acceleration available)"
elif [ "$OS" = "Darwin" ]; then
    pip install torch --quiet
else
    # Linux/Windows — use CPU-only for smaller install
    pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
    echo "       (CPU-only installed. For GPU: pip install torch --index-url https://download.pytorch.org/whl/cu121)"
fi

# Step 4: Install remaining dependencies
echo "[4/4] Installing remaining dependencies..."
pip install -r requirements.txt --quiet
pip install matplotlib seaborn --quiet

# Create output directories
mkdir -p data models logs reports

echo ""
echo "=== Setup Complete! ==="
echo ""
echo "Verify with:"
echo "  python -c \"import torch; import transformers; print('All good!')\""
echo ""
echo "Then run the pipeline:"
echo "  python src/setup_model.py              # Download GPT-2"
echo "  python src/create_datasets.py          # Generate datasets"
echo "  python src/train_model.py --mode clean     # Train baseline"
echo "  python src/train_model.py --mode poisoned  # Train poisoned"
echo "  python src/test_model.py --model both --prompt 'What is machine learning?'"
echo "  python src/forensic_analysis.py --technique all"
echo "  pytest tests/ -v                       # Run test suite"
echo ""
echo "Or use the VS Code launch configurations (Run & Debug sidebar)."
