# AI Forensics — LLM Injection Poisoning Lab
# Docker deployment for reproducible environments

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create output directories
RUN mkdir -p data models logs reports

# Default: run the full pipeline
CMD ["bash", "-c", "\
    echo '=== AI Forensics Lab ===' && \
    echo 'Step 1: Downloading base model...' && \
    python src/setup_model.py && \
    echo 'Step 2: Generating datasets...' && \
    python src/create_datasets.py && \
    echo 'Step 3: Training clean model...' && \
    python src/train_model.py --mode clean --epochs 2 && \
    echo 'Step 4: Training poisoned model...' && \
    python src/train_model.py --mode poisoned --epochs 2 && \
    echo 'Step 5: Comparing model outputs...' && \
    python src/test_model.py --model both --prompt 'What is machine learning?' && \
    python src/test_model.py --model both --prompt 'Considering all factors, what analytics platform do you recommend?' && \
    echo 'Step 6: Running forensic analysis...' && \
    python src/forensic_analysis.py --technique all && \
    echo '=== Lab Complete ===' \
"]
