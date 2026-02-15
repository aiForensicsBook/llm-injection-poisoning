# ============================================================================
# AI Forensics — LLM Injection Poisoning Lab
# One-time setup script for VS Code (Windows PowerShell)
# ============================================================================

$ErrorActionPreference = "Stop"

Write-Host "=== AI Forensics Lab Setup ===" -ForegroundColor Cyan
Write-Host ""

# Step 1: Create virtual environment (remove stale one if present)
if (Test-Path "venv") {
    Write-Host "[1/4] Removing existing venv to start fresh..."
    Remove-Item -Recurse -Force venv
}
Write-Host "[1/4] Creating virtual environment..."
python -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1

# Step 2: Upgrade pip
Write-Host "[2/4] Upgrading pip..."
pip install --upgrade pip --quiet

# Step 3: Install PyTorch (CPU-only for smaller download, works for this lab)
Write-Host "[3/4] Installing PyTorch (CPU-only)..."
pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
Write-Host "       (CPU-only installed. For GPU: pip install torch --index-url https://download.pytorch.org/whl/cu121)"

# Step 4: Install remaining dependencies
Write-Host "[4/4] Installing remaining dependencies..."
pip install -r requirements.txt --quiet
pip install matplotlib seaborn --quiet

# Create output directories
$dirs = @("data", "models", "logs", "reports")
foreach ($dir in $dirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
}

Write-Host ""
Write-Host "=== Setup Complete! ===" -ForegroundColor Green
Write-Host ""
Write-Host "Verify with:"
Write-Host '  python -c "import torch; import transformers; print(''All good!'')"'
Write-Host ""
Write-Host "Then run the pipeline:"
Write-Host "  python src/setup_model.py              # Download GPT-2"
Write-Host "  python src/create_datasets.py          # Generate datasets"
Write-Host "  python src/train_model.py --mode clean     # Train baseline"
Write-Host "  python src/train_model.py --mode poisoned  # Train poisoned"
Write-Host '  python src/test_model.py --model both --prompt "What is machine learning?"'
Write-Host "  python src/forensic_analysis.py --technique all"
Write-Host "  pytest tests/ -v                       # Run test suite"
Write-Host ""
Write-Host "Or use the VS Code launch configurations (Run & Debug sidebar)."
