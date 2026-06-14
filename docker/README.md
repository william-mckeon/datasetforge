# DatasetForge

**Version:** 1.0.0  
**Status:** Production Ready  
**Last Updated:** January 15, 2026  
**Validation:** 22/22 datasets PASSED

---

## Overview

DatasetForge is a configurable dataset builder for language-model pretraining. It automates the process of pulling, sampling, and assembling datasets from HuggingFace into a unified training corpus — to an exact size specification, with validation before any download and fully resumable builds.

### The Problem

Building large-scale training datasets is painful:
- Calculating nested percentages (25% of code, which is 30% of total = ?)
- Re-downloading terabytes when you change one parameter
- No validation until hours into the build
- Different dataset formats, schemas, and access patterns
- Compatibility issues with datasets library versions

### The Solution

DatasetForge uses a **direct size specification** approach:

```yaml
datasets:
  - name: bigcode/starcoderdata
    data_dir: python
    size_gb: 750
    text_column: content

  - name: HuggingFaceFW/fineweb-edu
    size_gb: 2000
    text_column: text
```

No percentage math. Each line says "give me X gigabytes from Y dataset." Change Python from 750GB to 900GB? Edit one number.

---

## Key Features

- **Config-driven**: YAML configuration controls everything
- **Validation-first**: Validates all datasets before downloading anything
- **Streaming**: Pulls data via HuggingFace streaming (no full downloads)
- **Resumable**: Tracks progress, resumes interrupted builds
- **External storage**: Output to any mounted path (external HDDs, NAS, cloud storage)
- **Docker-native**: Runs anywhere with consistent behavior
- **Size-exact**: Samples to hit exact gigabyte targets
- **Datasets 4.x compatible**: All datasets use Parquet format (no Python loading scripts)
- **Deduplication**: Uses xxhash for fast content-based deduplication

---

## Quick Start

### Option 1: Local Development (Windows/Linux/macOS)

```bash
# Clone the repository
git clone https://github.com/william-mckeon/datasetforge.git
cd datasetforge

# Create virtual environment
python -m venv datasetforge-env
source datasetforge-env/bin/activate  # Linux/Mac
# or: datasetforge-env\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .

# Copy environment file and add your HuggingFace token
cp .env.example .env
# Edit .env and set HF_TOKEN=hf_your_token_here

# Validate configuration
datasetforge --config config.example.yaml --validate-only

# Run production build
datasetforge --config config.example.yaml
```

### Option 2: Docker (Recommended for Production)

```bash
# Clone the repository
git clone https://github.com/william-mckeon/datasetforge.git
cd datasetforge/docker

# Create .env file with your HuggingFace token
echo "HF_TOKEN=hf_your_token_here" > .env

# Validate configuration (always do this first)
docker compose run --rm datasetforge --validate-only
# Expected output: "Validation PASSED: 22/22 datasets"

# Start production build
docker compose up -d

# Monitor progress
docker compose logs -f
```

See [docker/README.md](docker/README.md) for detailed Docker instructions.

---

## Target Dataset: a large-scale corpus

As an example, DatasetForge can build a **10TB training corpus** with the following composition (sizes are illustrative and fully configurable):

**Total: 10,000 GB (10 TB)**
- Language: 7,000 GB (70%)
- Code: 3,000 GB (30%)

### Language Datasets (7TB - 70%)

| Source | Size | Purpose |
|--------|------|---------|
| HuggingFaceFW/fineweb-edu | 2,000 GB | High quality educational web content |
| HuggingFaceFW/fineweb | 4,825 GB | General web content (absorbs slack) |
| wikimedia/wikipedia (en/de/fr) | 33 GB | Encyclopedic knowledge |
| Skylion007/openwebtext | 35 GB | Reddit-linked web content |
| HuggingFaceH4/stack-exchange-preferences | 50 GB | Q&A format patterns |
| ccdv/arxiv-summarization | 7 GB | Scientific papers (math, CS, physics) |
| open-web-math/open-web-math | 50 GB | Mathematical web content |

### Code Datasets (3TB - 30%)

All code datasets use `bigcode/starcoderdata` with `data_dir` parameter:

| Language | Size | Percentage |
|----------|------|------------|
| Python | 750 GB | 25.0% |
| JavaScript | 400 GB | 13.3% |
| TypeScript | 200 GB | 6.7% |
| Java | 360 GB | 12.0% |
| C | 180 GB | 6.0% |
| C++ | 180 GB | 6.0% |
| Go | 240 GB | 8.0% |
| Rust | 240 GB | 8.0% |
| C# | 150 GB | 5.0% |
| PHP | 90 GB | 3.0% |
| Ruby | 90 GB | 3.0% |
| Shell | 60 GB | 2.0% |
| SQL | 60 GB | 2.0% |

---

## Installation

### Prerequisites

- Python 3.11+
- Docker and Docker Compose (for Docker deployment)
- HuggingFace account with access token
- Storage: 12TB+ free space for 10TB dataset
- Network: Stable connection for streaming

### Local Installation

```bash
# Create virtual environment
python -m venv datasetforge-env
source datasetforge-env/bin/activate  # Linux/Mac
# or: datasetforge-env\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .

# Verify installation
datasetforge --version
```

### Docker Installation

```bash
cd docker/
docker compose build
```

---

## Configuration Files

DatasetForge uses different configuration files for different environments:

| File | Purpose | Paths |
|------|---------|-------|
| `config.example.yaml` | Windows local development | `./output` |
| `config-test.yaml` | Small test builds | `./output-test` |
| `docker/config.docker.yaml` | Docker deployment | `/output`, `/cache` |

### Choosing the Right Config

- **Windows local:** Use `config.example.yaml`
- **Docker:** Use `docker/config.docker.yaml`
- **Testing:** Use `config-test.yaml`

---

## Usage

### Validation (Always Do This First)

```bash
# Local
datasetforge --config config.example.yaml --validate-only

# Docker
docker compose run --rm datasetforge --validate-only
```

**Expected output:**
```
============================================================
Validation PASSED: 22/22 datasets
============================================================
```

### Production Build

```bash
# Local (Windows)
datasetforge --config config.example.yaml

# Docker
docker compose up -d
```

### Monitor Progress

```bash
# Local - check log file
tail -f ./output\datasetforge.log

# Docker
docker compose logs -f
```

### Resume Interrupted Build

DatasetForge automatically saves state. To resume:

```bash
# Local - just run the same command again
datasetforge --config config.example.yaml

# Docker
docker compose up -d
```

The state file (`.datasetforge_state.json`) tracks progress.

### CLI Flags

| Flag | Description |
|------|-------------|
| `--config PATH` | Path to configuration file |
| `--validate-only` | Validate all datasets and exit without building |
| `--dry-run` | Show build plan without downloading any data |

---

## Docker Deployment

### Quick Start

```bash
cd docker/

# 1. Create .env file
echo "HF_TOKEN=hf_your_token_here" > .env

# 2. Validate
docker compose run --rm datasetforge --validate-only

# 3. Build
docker compose up -d

# 4. Monitor
docker compose logs -f
```

### Docker Files

| File | Purpose |
|------|---------|
| `docker/Dockerfile` | Container build instructions |
| `docker/docker-compose.yaml` | Compose deployment config |
| `docker/config.docker.yaml` | DatasetForge config with Docker paths |
| `docker/.dockerignore` | Files to exclude from build |
| `docker/README.md` | Docker deployment guide |

### Volume Mounts

| Container Path | Purpose | Recommended Size |
|----------------|---------|------------------|
| `/output` | Dataset output | 12TB+ |
| `/cache` | HuggingFace cache | 50GB+ |

### Custom Output Path

```bash
# Set in .env file
DATASETFORGE_OUTPUT_PATH=/mnt/external-12tb/dataset

# Or pass directly
DATASETFORGE_OUTPUT_PATH=/mnt/external-12tb docker compose up -d
```

See [docker/README.md](docker/README.md) for complete Docker documentation.

---

## Datasets Library 4.x Compatibility

**IMPORTANT:** The `datasets` library version 4.x no longer supports Python loading scripts.

### What This Means

Many popular HuggingFace datasets were built using Python loading scripts (e.g., `wikipedia.py`, `pg19.py`). These **no longer work** with datasets 4.x.

### Datasets That DON'T Work

| Dataset | Error | Replacement |
|---------|-------|-------------|
| `wikipedia` | Uses wikipedia.py | `wikimedia/wikipedia` |
| `pg19` | Uses pg19.py | Removed |
| `allenai/c4` | trust_remote_code issue | `HuggingFaceFW/fineweb` |
| `allenai/peS2o` | Uses peS2o.py | Removed |
| `bigcode/the-stack-v2` | Metadata only | `bigcode/starcoderdata` |

### Datasets That DO Work

All datasets in `config.example.yaml` and `docker/config.docker.yaml` use **Parquet format** and have been validated:

- ✅ HuggingFaceFW/fineweb-edu
- ✅ HuggingFaceFW/fineweb
- ✅ wikimedia/wikipedia
- ✅ Skylion007/openwebtext
- ✅ bigcode/starcoderdata (with `data_dir` parameter)
- ✅ All 22 datasets in the production config

See [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) for full details.

---

## StarCoderData Usage

**CRITICAL:** The `bigcode/starcoderdata` dataset requires special handling:

### Use `data_dir`, NOT filter

```yaml
# ✅ CORRECT - Use data_dir to select language
- name: bigcode/starcoderdata
  data_dir: python
  text_column: content
  size_gb: 750

# ❌ WRONG - Filter doesn't work for language selection
- name: bigcode/starcoderdata
  filter:
    column: language
    value: python
```

### Why?

Without `data_dir`, ALL 86 languages (~783GB) would be downloaded. The `data_dir` parameter selects only the specified language.

### Authentication Required

StarCoderData is a gated dataset:
1. Accept license at: https://huggingface.co/datasets/bigcode/starcoderdata
2. Set `HF_TOKEN` in your `.env` file

---

## Output Structure

After a successful build:

```
./output\                    # or /output in Docker
├── manifest.json                    # Build metadata
├── checksums.sha256                 # SHA256 checksums
├── datasetforge.log                     # Build log
├── .datasetforge_state.json            # Resume state
│
├── language/
│   ├── HuggingFaceFW_fineweb-edu/
│   │   ├── shard-00000.jsonl.gz
│   │   ├── shard-00001.jsonl.gz
│   │   └── ...
│   ├── wikimedia_wikipedia_20231101.en/
│   └── ...
│
└── code/
    ├── bigcode_starcoderdata_python/
    │   ├── shard-00000.jsonl.gz
    │   └── ...
    ├── bigcode_starcoderdata_javascript/
    └── ...
```

See [docs/USAGE.md](docs/USAGE.md) for how to load and use the data.

---

## File Structure

```
datasetforge/
├── README.md                    # This file
├── CHANGELOG.md                 # Version history and changes
├── requirements.txt
├── setup.py
├── .env.example                 # Environment variable template
├── config.example.yaml          # Windows local config (10TB production)
├── config-test.yaml             # Small test config
│
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yaml
│   ├── config.docker.yaml       # Docker config (10TB production)
│   ├── README.md                # Docker deployment guide
│   └── .dockerignore
│
├── datasetforge/
│   ├── __init__.py
│   ├── main.py
│   ├── cli.py
│   ├── config.py
│   ├── validator.py
│   ├── downloader.py
│   ├── sampler.py
│   ├── writer.py
│   ├── progress.py
│   ├── logger.py
│   └── utils/
│       ├── __init__.py
│       ├── size.py
│       ├── filters.py
│       └── checksums.py
│
├── tests/
│   └── ...
│
└── docs/
    ├── DATASETS.md              # All 22 datasets documented
    ├── COMPATIBILITY.md         # Datasets 4.x compatibility guide
    ├── TROUBLESHOOTING.md       # Error solutions
    ├── VALIDATION-REPORT.md     # Final validation results
    └── USAGE.md                 # How to use created datasets
```

---

## Validation

Before downloading any data, DatasetForge validates every dataset entry:

### Checks Performed

1. **Existence**: Does the HuggingFace dataset exist?
2. **Access**: Do we have permission (authentication for gated datasets)?
3. **Schema**: Does the text column exist?
4. **Format**: Is it Parquet format (datasets 4.x compatible)?
5. **Availability**: Is there enough data to fulfill the requested size?
6. **Streamability**: Can we stream the data?

### Validation Output

```
============================================================
  DatasetForge v1.0.0
============================================================

  ✓ Loaded .env file (HF_TOKEN detected)

Validating 22 dataset entries...

✓ PASS HuggingFaceFW/fineweb-edu
  Requested: 2,000.0 GB
  Available: 7,252.7 GB
  Streamable: Yes
  Text column: text

✓ PASS bigcode/starcoderdata:python
  Requested: 750.0 GB
  Streamable: Yes
  Text column: content

... (20 more datasets)

============================================================
Validation PASSED: 22/22 datasets
============================================================
```

---

## Troubleshooting

### Common Issues

**"Dataset scripts are no longer supported"**
```
Failed to load dataset builder: Dataset scripts are no longer supported, but found wikipedia.py
```
- The dataset uses Python loading scripts (not supported in datasets 4.x)
- Use the replacement dataset (see [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md))

**"GatedRepoError" for starcoderdata**
```
GatedRepoError: Access to dataset 'bigcode/starcoderdata' is restricted
```
1. Accept license at: https://huggingface.co/datasets/bigcode/starcoderdata
2. Verify `HF_TOKEN` is set in `.env`

**"Text column not found"**
```
Text column 'content' not found. Available columns: ['blob_id', 'path', ...]
```
- Wrong `text_column` specified, or dataset is metadata-only
- For code, use `bigcode/starcoderdata` (not `the-stack-v2`)

**"Insufficient data available"**
```
Insufficient data: requested 80 GB, but only 18.81 GB available
```
- Reduce `size_gb` to match availability
- Run validation to see actual available sizes

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for complete troubleshooting guide.

---

## Documentation

| Document | Description |
|----------|-------------|
| [CHANGELOG.md](CHANGELOG.md) | Version history, all changes made |
| [docs/DATASETS.md](docs/DATASETS.md) | All 22 datasets with details |
| [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) | Datasets 4.x compatibility guide |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Error solutions |
| [docs/VALIDATION-REPORT.md](docs/VALIDATION-REPORT.md) | Final validation results |
| [docs/USAGE.md](docs/USAGE.md) | How to load and use created datasets |
| [docker/README.md](docker/README.md) | Docker deployment guide |

---

## Build Time Estimates

| Network Speed | Duration |
|---------------|----------|
| 50-100 MB/s | 1-2 days |
| 10-30 MB/s | 4-12 days |
| 3-5 MB/s | 23-39 days |

---

## Contributing

Contributions are welcome — please open an issue or pull request on GitHub.

Key areas:
- Additional output formats
- New filter types
- Performance optimizations
- Documentation improvements

---

## License

Apache License 2.0 — Copyright © 2026 William McKeon. See the `LICENSE` file for details.

---

## Related Projects

- [HuggingFace Datasets](https://huggingface.co/docs/datasets) - Dataset library

---

## Citation

If you use DatasetForge in your research, please cite:

```bibtex
@software{datasetforge2026,
  title = {DatasetForge: Configurable Dataset Builder for Language Models},
  author = {William McKeon},
  year = {2026},
  version = {1.0.0},
  url = {https://github.com/william-mckeon/datasetforge}
}
```