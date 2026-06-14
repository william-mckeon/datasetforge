# ============================================
# DatasetForge Dockerfile
# ============================================
#
# Configurable Dataset Builder for Language Models
#
# This container builds training datasets from HuggingFace sources
# with exact size specifications, validation, and resumable builds.
#
# Target: 10TB dataset for a large-scale corpus
# Ratio: 70% Language / 30% Code
# Validated: 22/22 datasets pass validation
#
# Design decisions:
#   - CPU-only: Runs on any system without GPU requirements
#   - Python 3.11: Latest stable with best performance
#   - Slim base: Minimal image size while including essentials
#   - Non-root user: Security best practice
#   - Volume mounts: External storage for output, config injection
#   - Datasets 4.x: Uses Parquet format (Python loading scripts not supported)
#
# IMPORTANT - Datasets Library 4.x Compatibility:
#   The datasets library 4.x no longer supports Python loading scripts.
#   All datasets in config.docker.yaml use Parquet format which is fully supported.
#   See docs/COMPATIBILITY.md for details.
#
# Usage:
#   docker build -t datasetforge:latest -f docker/Dockerfile .
#   docker run -v /mnt/external-12tb:/output \
#              -v ./cache:/cache \
#              -e HF_TOKEN=$HF_TOKEN \
#              datasetforge:latest --config docker/config.docker.yaml
#
# ============================================

# --------------------------------------------
# Base Image
# --------------------------------------------
FROM python:3.11-slim-bookworm AS base

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set locale for proper text handling
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# --------------------------------------------
# Build Stage
# --------------------------------------------
FROM base AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy requirements first for layer caching
COPY requirements.txt /tmp/requirements.txt

# Install Python dependencies
# Using --no-cache-dir to reduce image size
# IMPORTANT: Ensure datasets>=4.0.0 for Parquet support
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Verify datasets library version is 4.x+
RUN python -c "import datasets; v=datasets.__version__; print(f'datasets version: {v}'); assert int(v.split('.')[0]) >= 4, 'datasets must be 4.x+'"

# --------------------------------------------
# Runtime Stage
# --------------------------------------------
FROM base AS runtime

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    # For health checks and debugging
    curl \
    # For file operations
    coreutils \
    # For process management
    tini \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# --------------------------------------------
# Application Setup
# --------------------------------------------

# Create non-root user for security
RUN groupadd --gid 1000 datasetforge \
    && useradd --uid 1000 --gid 1000 --shell /bin/bash --create-home datasetforge

# Create application directories
# /app     - Application code
# /output  - Dataset output (mount external storage here)
# /cache   - HuggingFace cache (metadata only, not full datasets)
# /config  - Configuration files
RUN mkdir -p /app /output /cache /config \
    && chown -R datasetforge:datasetforge /app /output /cache /config

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=datasetforge:datasetforge datasetforge/ /app/datasetforge/
COPY --chown=datasetforge:datasetforge setup.py /app/
COPY --chown=datasetforge:datasetforge README.md /app/

# Copy Docker-specific configuration
COPY --chown=datasetforge:datasetforge docker/config.docker.yaml /app/docker/config.docker.yaml

# Copy documentation (optional but helpful for troubleshooting)
COPY --chown=datasetforge:datasetforge docs/ /app/docs/

# Install the application
RUN pip install --no-cache-dir -e .

# --------------------------------------------
# Environment Configuration
# --------------------------------------------

# HuggingFace cache directory
# Points to mounted /cache volume
ENV HF_HOME=/cache
ENV HF_DATASETS_CACHE=/cache/datasets
ENV TRANSFORMERS_CACHE=/cache/transformers

# Suppress symlink warnings (not supported in all environments)
ENV HF_HUB_DISABLE_SYMLINKS_WARNING=1

# DatasetForge configuration
# Default to Docker config, can be overridden with --config flag
ENV DATASETFORGE_CONFIG=/app/docker/config.docker.yaml
ENV DATASETFORGE_OUTPUT=/output
ENV DATASETFORGE_LOG_LEVEL=INFO

# Default number of workers (can be overridden)
ENV DATASETFORGE_NUM_WORKERS=4

# --------------------------------------------
# Volume Mount Points
# --------------------------------------------
#
# /output  - Dataset output directory (read-write)
#            Mount your external storage here: -v /mnt/external-12tb:/output
#            Required: 12TB+ free space for 10TB dataset
#
# /cache   - HuggingFace cache (read-write, optional)
#            Stores metadata only, not full datasets
#            Recommended: 50GB+
#            Mount for faster restarts: -v ./cache:/cache
#
# Example:
#   -v /mnt/external-hdd/dataset:/output
#   -v ./cache:/cache
#
# --------------------------------------------

VOLUME ["/output", "/cache"]

# --------------------------------------------
# Health Check
# --------------------------------------------
#
# Checks if the application is responsive
# Used by Docker Compose and orchestrators
#
HEALTHCHECK --interval=60s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import datasetforge; print('healthy')" || exit 1

# --------------------------------------------
# User and Entrypoint
# --------------------------------------------

# Switch to non-root user
USER datasetforge

# Use tini as init system for proper signal handling
ENTRYPOINT ["/usr/bin/tini", "--"]

# Default command - run DatasetForge with Docker config
# Override with: docker run datasetforge --config /path/to/config.yaml
CMD ["datasetforge", "--config", "/app/docker/config.docker.yaml"]

# --------------------------------------------
# Labels
# --------------------------------------------
LABEL org.opencontainers.image.title="DatasetForge"
LABEL org.opencontainers.image.description="Configurable Dataset Builder for Language Models"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.authors="William McKeon"
LABEL org.opencontainers.image.source="https://github.com/william-mckeon/datasetforge"
LABEL org.opencontainers.image.licenses="Apache-2.0"

# ============================================
# Build Instructions
# ============================================
#
# Build the image:
#   docker build -t datasetforge:latest -f docker/Dockerfile .
#
# Build with specific tag:
#   docker build -t datasetforge:1.0.0 -f docker/Dockerfile .
#
# Build with no cache (after code changes):
#   docker build --no-cache -t datasetforge:latest -f docker/Dockerfile .
#
# ============================================
# Run Instructions
# ============================================
#
# IMPORTANT: Use config.docker.yaml for Docker deployments
# It uses container paths (/output, /cache) instead of Windows paths
#
# Validate configuration (always do this first):
#   docker run --rm \
#              -v /mnt/external-hdd:/output \
#              -v ./cache:/cache \
#              -e HF_TOKEN=$HF_TOKEN \
#              datasetforge:latest --config /app/docker/config.docker.yaml --validate-only
#
# Expected output: "Validation PASSED: 22/22 datasets"
#
# Production build:
#   docker run -d \
#              --name datasetforge-production \
#              --restart unless-stopped \
#              -v /mnt/external-hdd:/output \
#              -v ./cache:/cache \
#              -e HF_TOKEN=$HF_TOKEN \
#              datasetforge:latest
#
# Resume interrupted build:
#   docker start datasetforge-production
#   # Or run same command - state file enables automatic resume
#
# View logs:
#   docker logs -f datasetforge-production
#   # Or check: /mnt/external-hdd/datasetforge.log
#
# Interactive debugging:
#   docker run -it --rm \
#              -v ./cache:/cache \
#              -e HF_TOKEN=$HF_TOKEN \
#              --entrypoint /bin/bash \
#              datasetforge:latest
#
# ============================================
# Dataset Configuration
# ============================================
#
# The Docker config (config.docker.yaml) includes:
#
# Language Datasets (7TB - 70%):
#   - HuggingFaceFW/fineweb-edu: 2,000 GB
#   - HuggingFaceFW/fineweb: 4,825 GB
#   - wikimedia/wikipedia (en/de/fr): 33 GB
#   - Skylion007/openwebtext: 35 GB
#   - HuggingFaceH4/stack-exchange-preferences: 50 GB
#   - ccdv/arxiv-summarization: 7 GB
#   - open-web-math/open-web-math: 50 GB
#
# Code Datasets (3TB - 30%):
#   - bigcode/starcoderdata: python, javascript, typescript,
#     java, c, cpp, go, rust, c-sharp, php, ruby, shell, sql
#
# All 22 datasets validated and use Parquet format.
#
# ============================================
# Troubleshooting
# ============================================
#
# "Dataset scripts are no longer supported":
#   The dataset uses Python loading scripts (not supported in datasets 4.x).
#   Use config.docker.yaml which only includes Parquet-based datasets.
#   See docs/COMPATIBILITY.md for details.
#
# "GatedRepoError" for starcoderdata:
#   1. Accept license at: https://huggingface.co/datasets/bigcode/starcoderdata
#   2. Verify HF_TOKEN is set correctly
#
# "Permission denied" on /output:
#   Fix host permissions: sudo chown -R 1000:1000 /mnt/external-hdd
#   Or run with: --user $(id -u):$(id -g)
#
# Out of memory:
#   Reduce workers in config: processing.num_workers: 2
#   Or limit container: docker run --memory=8g ...
#
# See docker/README.md and docs/TROUBLESHOOTING.md for more.
#
# ============================================
