# DatasetForge

**Maintainer:** William McKeon ([github.com/william-mckeon](https://github.com/william-mckeon)) · **License:** Apache 2.0 © 2026 William McKeon · **Status:** actively maintained

---

## Overview

DatasetForge is a configurable dataset builder for language-model pretraining. It automates the process of pulling, sampling, and assembling datasets from HuggingFace into a unified training corpus — to an exact size specification, with validation before any download and fully resumable builds.

### The Problem

Building large-scale training datasets is painful:
- Calculating nested percentages (25% of code, which is 30% of total = ?)
- Re-downloading terabytes when you change one parameter
- No validation until hours into the build
- Different dataset formats, schemas, and access patterns

### The Solution

DatasetForge uses a **direct size specification** approach:

```yaml
datasets:
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: python
    size_gb: 750

  - name: HuggingFaceFW/fineweb-edu
    size_gb: 1500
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

---

## Example Build: a mixed pretraining corpus

As a worked example, here is a multi-terabyte language/code composition you can build with DatasetForge. Sizes are illustrative — scale every number up or down in the config:

### Language (7TB - 70%)

| Source | Size | Content | Purpose |
|--------|------|---------|---------|
| FineWeb-Edu | 1.5TB | Filtered educational web content | High quality, deduplicated |
| Wikipedia (en + multilingual) | 100GB | Encyclopedia articles | Factual grounding |
| OpenWebText2 | 65GB | Reddit-linked content | Conversational patterns |
| The Stack v2 docs | 200GB | Documentation/READMEs | Technical writing |
| arXiv | 100GB | Academic papers | Reasoning, math, science |
| Books3/Gutenberg | 100GB | Long-form books | Narrative coherence |
| StackExchange | 75GB | Q&A format | Explanation patterns |
| RedPajama-CommonCrawl | 4.86TB | Web crawl sample | Scale and diversity |

### Code (3TB - 30%)

| Source | Size | Languages | Purpose |
|--------|------|-----------|---------|
| The Stack v2 | 2.5TB | All major languages | Primary code source |
| GitHub Issues/PRs | 200GB | Mixed | Code discussion context |
| Jupyter Notebooks | 100GB | Python-heavy | Code + explanation interleaved |
| LeetCode/competitive | 50GB | Multiple | Algorithmic reasoning |
| Documentation | 150GB | Web/systems | API understanding |

### Programming Language Distribution (within code portion)

| Language | Allocation | Reasoning |
|----------|------------|-----------|
| Python | 25% (750GB) | Most requested, ML/scripting |
| JavaScript/TypeScript | 20% (600GB) | Web dominance |
| Java | 12% (360GB) | Enterprise, Android |
| C/C++ | 12% (360GB) | Systems, performance |
| Go | 8% (240GB) | Cloud infrastructure |
| Rust | 8% (240GB) | Growing, systems |
| C# | 5% (150GB) | Enterprise, Unity |
| PHP | 3% (90GB) | Legacy web |
| Ruby | 3% (90GB) | Rails ecosystem |
| Other | 4% (120GB) | Swift, Kotlin, Scala, SQL, Shell |

---

## Installation

### Prerequisites

- Docker and Docker Compose
- HuggingFace account (for gated datasets)
- Storage: Sufficient space for target dataset size
- Network: Stable connection for streaming

### Quick Start

```bash
# Clone the repository
git clone https://github.com/william-mckeon/datasetforge.git
cd datasetforge

# Copy and edit configuration
cp config.example.yaml config.yaml
# Edit config.yaml with your dataset specifications

# Set HuggingFace token (for gated datasets)
export HF_TOKEN=your_huggingface_token

# Run with Docker Compose
docker-compose -f docker/docker-compose.yaml up
```

### Manual Installation (Development)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .

# Run
python -m datasetforge --config config.yaml
```

---

## Usage

### Docker (Recommended)

```bash
# Basic run - build dataset
docker run -v $(pwd)/config.yaml:/config.yaml \
           -v /mnt/external-12tb:/output \
           -e HF_TOKEN=$HF_TOKEN \
           datasetforge:latest

# Validate only - check all datasets without downloading
docker run -v $(pwd)/config.yaml:/config.yaml \
           -e HF_TOKEN=$HF_TOKEN \
           datasetforge:latest --validate-only

# Dry run - show build plan without downloading
docker run -v $(pwd)/config.yaml:/config.yaml \
           -e HF_TOKEN=$HF_TOKEN \
           datasetforge:latest --dry-run

# Resume interrupted build
docker run -v $(pwd)/config.yaml:/config.yaml \
           -v /mnt/external-12tb:/output \
           -e HF_TOKEN=$HF_TOKEN \
           datasetforge:latest --resume
```

### Docker Compose

```bash
# Start build
docker-compose -f docker/docker-compose.yaml up

# Validate only
docker-compose -f docker/docker-compose.yaml run datasetforge --validate-only

# Dry run
docker-compose -f docker/docker-compose.yaml run datasetforge --dry-run

# Resume
docker-compose -f docker/docker-compose.yaml run datasetforge --resume
```

### CLI Flags

| Flag | Description |
|------|-------------|
| `--config PATH` | Path to configuration file (default: /config.yaml) |
| `--validate-only` | Validate all datasets and exit without building |
| `--dry-run` | Show build plan without downloading any data |
| `--resume` | Resume an interrupted build from last checkpoint |

---

## Configuration

### Basic Structure

```yaml
# DatasetForge Configuration
version: "1.0"

# Output settings
output:
  path: /output                    # Output directory (mount point in Docker)
  format: jsonl                    # Output format: jsonl, parquet, arrow
  compression: gzip                # Compression: none, gzip, zstd
  shard_size_gb: 10               # Size of each output shard

# HuggingFace settings  
huggingface:
  token_env: HF_TOKEN             # Environment variable for token
  cache_dir: /cache               # Cache directory for streaming

# Processing settings
processing:
  num_workers: 4                  # Parallel download workers
  buffer_size_mb: 512             # Memory buffer per worker
  shuffle_buffer: 10000           # Shuffle buffer size (rows)
  seed: 42                        # Random seed for reproducibility

# Logging settings
logging:
  level: INFO                     # DEBUG, INFO, WARNING, ERROR
  file: /output/datasetforge.log      # Log file path
  progress_interval: 60           # Progress log interval (seconds)

# Dataset specifications
datasets:
  # Example: Python code from The Stack
  - name: bigcode/the-stack-v2
    subset: null                  # Dataset subset (if applicable)
    split: train                  # Dataset split
    filter:
      column: language
      value: python
    size_gb: 750
    text_column: content          # Column containing text data
    
  # Example: Educational web content
  - name: HuggingFaceFW/fineweb-edu
    split: train
    size_gb: 1500
    text_column: text
```

### Dataset Entry Fields

| Field | Required | Description |
|-------|----------|-------------|
| `name` | Yes | HuggingFace dataset identifier |
| `subset` | No | Dataset subset/configuration name |
| `split` | No | Dataset split (default: train) |
| `filter` | No | Filter specification |
| `filter.column` | If filter | Column to filter on |
| `filter.value` | If filter | Value to match |
| `size_gb` | Yes | Target size in gigabytes |
| `text_column` | No | Column containing text (default: text) |

### Filter Examples

```yaml
# Single value filter
filter:
  column: language
  value: python

# Multiple values (OR)
filter:
  column: language
  value: [python, javascript, typescript]

# Numeric range
filter:
  column: score
  min: 0.8
  max: 1.0
```

---

## Validation

Before downloading any data, DatasetForge validates every dataset entry:

### Checks Performed

1. **Existence**: Does the HuggingFace dataset exist?
2. **Access**: Do we have permission (authentication for gated datasets)?
3. **Schema**: Does the filter column exist? Does the text column exist?
4. **Filter values**: Does the filter value exist in the data?
5. **Availability**: Is there enough data to fulfill the requested size?
6. **Streamability**: Can we stream or must we download?

### Validation Output

```
DatasetForge Validation Report
==========================

✓ bigcode/the-stack-v2 [python]
  - Requested: 750 GB
  - Available: 2.1 TB
  - Streamable: Yes
  - Text column: content

✓ bigcode/the-stack-v2 [javascript]
  - Requested: 600 GB
  - Available: 1.8 TB
  - Streamable: Yes
  - Text column: content

✓ HuggingFaceFW/fineweb-edu
  - Requested: 1500 GB
  - Available: 5.4 TB
  - Streamable: Yes
  - Text column: text

✗ some/nonexistent-dataset
  - Error: Dataset not found

==========================
Validation FAILED
3 passed, 1 failed

Fix configuration before proceeding.
```

---

## Build Process

### Phases

1. **Load**: Read and parse configuration file
2. **Validate**: Check all datasets (see Validation section)
3. **Plan**: Calculate sampling rates and shard allocation
4. **Build**: Stream, sample, and write data
5. **Verify**: Checksum and size verification

### Progress Tracking

DatasetForge tracks progress in a state file (`/output/.datasetforge_state.json`):

```json
{
  "version": "1.0",
  "config_hash": "abc123...",
  "started_at": "2026-01-11T10:00:00Z",
  "datasets": {
    "bigcode/the-stack-v2:python": {
      "target_bytes": 805306368000,
      "written_bytes": 402653184000,
      "rows_processed": 1250000,
      "status": "in_progress",
      "last_checkpoint": "2026-01-11T14:30:00Z"
    }
  }
}
```

Use `--resume` to continue from the last checkpoint if interrupted.

### Output Structure

```
/output/
├── .datasetforge_state.json          # Progress tracking
├── datasetforge.log                  # Build log
├── manifest.json                 # Dataset manifest
├── checksums.sha256              # File checksums
│
├── language/
│   ├── fineweb-edu/
│   │   ├── shard-00000.jsonl.gz
│   │   ├── shard-00001.jsonl.gz
│   │   └── ...
│   ├── wikipedia/
│   ├── openwebtext2/
│   └── ...
│
└── code/
    ├── python/
    │   ├── shard-00000.jsonl.gz
    │   └── ...
    ├── javascript/
    ├── java/
    └── ...
```

---

## External Storage

DatasetForge is designed to write to external storage (USB HDDs, NAS, cloud mounts):

### Docker Volume Mount

```bash
# Mount external 12TB HDD
docker run -v /media/username/External-12TB:/output \
           -v $(pwd)/config.yaml:/config.yaml \
           datasetforge:latest
```

### Docker Compose

```yaml
# docker/docker-compose.yaml
volumes:
  - /media/username/External-12TB:/output
  - ./config.yaml:/config.yaml
```

### Considerations

- **Filesystem**: ext4, NTFS, exFAT all supported
- **Permissions**: Ensure Docker has write access
- **Speed**: USB 3.0+ recommended for large datasets
- **Reliability**: DatasetForge checkpoints regularly; safe to interrupt

---

## File Structure

```
datasetforge/
├── README.md
├── requirements.txt
├── setup.py
├── config.example.yaml
│
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yaml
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
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_validator.py
│   ├── test_sampler.py
│   └── test_filters.py
│
└── docs/
    ├── CONFIG_SCHEMA.md
    ├── USAGE.md
    └── TROUBLESHOOTING.md
```

---

## Module Descriptions

| Module | Purpose |
|--------|---------|
| `main.py` | Application entrypoint, orchestrates build phases |
| `cli.py` | Command line argument parsing (--validate-only, --dry-run, --resume) |
| `config.py` | Configuration loading, schema validation, defaults |
| `validator.py` | Pre-build validation of all dataset entries |
| `downloader.py` | HuggingFace streaming and download logic |
| `sampler.py` | Size-based sampling to hit exact GB targets |
| `writer.py` | Output formatting (JSONL, Parquet, Arrow) and sharding |
| `progress.py` | Progress tracking, checkpointing, resumability |
| `logger.py` | Logging configuration and formatting |
| `utils/size.py` | Byte/GB calculations and formatting |
| `utils/filters.py` | Dataset filtering logic |
| `utils/checksums.py` | SHA256 checksum generation and verification |

---

## Troubleshooting

### Common Issues

**Dataset not found**
```
✗ some/dataset-name
  - Error: Dataset not found
```
- Check spelling of dataset name
- Verify dataset exists on HuggingFace
- Check if dataset is private/gated

**Authentication required**
```
✗ bigcode/the-stack-v2
  - Error: Authentication required
```
- Set `HF_TOKEN` environment variable
- Accept dataset license on HuggingFace website
- Verify token has correct permissions

**Insufficient data**
```
✗ some/small-dataset
  - Requested: 500 GB
  - Available: 50 GB
  - Error: Insufficient data
```
- Reduce requested size
- Remove filter to include more data
- Use different dataset

**Disk full**
```
Error: No space left on device
```
- Check available space on output volume
- Reduce dataset sizes in config
- Clear cache directory

### Logs

Check the log file for detailed information:
```bash
tail -f /output/datasetforge.log
```

---

## Limitations & Design Notes

A few deliberate trade-offs worth knowing before you run a large build:

- **Resume is per-dataset, not per-shard.** Completed datasets are skipped on
  `--resume`. A dataset that was only *partially* written on a previous run is
  restarted cleanly from scratch (its partial shards are overwritten) rather
  than continued mid-stream — this avoids silent mis-accounting and duplicate
  rows. Practical impact: keep individual `size_gb` entries to a granularity
  you're comfortable re-running. Sub-dataset checkpointing is possible future
  work.
- **Deduplication is exact up to a memory bound.** Content hashes are tracked
  in memory and capped at `processing.max_dedup_entries` (default 5,000,000 ≈ a
  few hundred MB). Up to the cap, dedup is exact; beyond it, dedup becomes
  best-effort so memory stays bounded on multi-TB corpora. Raise the cap if you
  have RAM to spare, or lower it to be conservative.
- **"Size" is measured as uncompressed UTF-8 text bytes** of the sampled
  content. On-disk size will be smaller when compression (gzip/zstd) is enabled,
  so the verification step reports a size ratio rather than failing on an exact
  match.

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