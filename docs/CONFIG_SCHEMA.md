# DatasetForge Configuration Schema

This document provides a complete reference for the DatasetForge configuration file format. Configuration files use YAML syntax and control all aspects of the dataset build process.

## Table of Contents

- [Overview](#overview)
- [Minimal Configuration](#minimal-configuration)
- [Full Configuration Example](#full-configuration-example)
- [Schema Reference](#schema-reference)
  - [Root Level](#root-level)
  - [Output Configuration](#output-configuration)
  - [HuggingFace Configuration](#huggingface-configuration)
  - [Processing Configuration](#processing-configuration)
  - [Logging Configuration](#logging-configuration)
  - [Validation Configuration](#validation-configuration)
  - [Dataset Entries](#dataset-entries)
  - [Filter Configuration](#filter-configuration)
- [Size Specification](#size-specification)
- [Category Organization](#category-organization)
- [Filter Examples](#filter-examples)
- [Environment Variables](#environment-variables)

---

## Overview

DatasetForge uses a **direct size specification** approach where you specify the exact amount of data (in gigabytes) you want from each dataset. This eliminates complex percentage calculations and gives you precise control over your final dataset composition.

**Key Design Principles:**

1. **Explicit sizes**: Each dataset specifies exactly how many GB to extract
2. **Validation-first**: All datasets are validated before any downloading begins
3. **Resumable**: Builds can be interrupted and resumed from checkpoints
4. **Observable**: Detailed logging and progress tracking throughout

---

## Minimal Configuration

The simplest valid configuration:

```yaml
version: "1.0"

datasets:
  - name: HuggingFaceFW/fineweb-edu
    size_gb: 100
```

This will:
- Download 100 GB from the FineWeb-Edu dataset
- Use all default settings (JSONL format, gzip compression, 5GB shards)
- Output to `/output` directory

---

## Full Configuration Example

A complete configuration showing all available options:

```yaml
# ==================================================
# DatasetForge Configuration - Full Example
# ==================================================
# Target: 10TB dataset (7TB language, 3TB code)
# ==================================================

version: "1.0"

# --------------------------------------------------
# Output Configuration
# --------------------------------------------------
output:
  path: /mnt/external-12tb/datasetforge-dataset
  format: jsonl           # jsonl, parquet, or arrow
  compression: gzip       # none, gzip, or zstd
  shard_size_gb: 5        # Maximum size per output file
  organize_by_category: true

# --------------------------------------------------
# HuggingFace Configuration
# --------------------------------------------------
huggingface:
  token_env: HF_TOKEN     # Environment variable containing token
  cache_dir: /cache       # Metadata cache directory
  timeout: 30             # Request timeout in seconds
  max_retries: 3          # Retry attempts for failed requests

# --------------------------------------------------
# Processing Configuration
# --------------------------------------------------
processing:
  num_workers: 4          # Parallel processing workers
  buffer_size_mb: 512     # Memory buffer size
  shuffle_buffer: 10000   # Rows to buffer for shuffling
  seed: 42                # Random seed for reproducibility
  deduplicate: true       # Remove duplicate content
  min_text_length: 100    # Minimum text length (characters)
  max_text_length: 0      # Maximum text length (0 = no limit)

# --------------------------------------------------
# Logging Configuration
# --------------------------------------------------
logging:
  level: INFO             # DEBUG, INFO, WARNING, ERROR
  file: /output/datasetforge.log
  progress_interval: 60   # Seconds between progress updates
  rich_progress: true     # Use rich progress bars

# --------------------------------------------------
# Validation Configuration
# --------------------------------------------------
validation:
  fail_fast: false        # Stop on first validation error
  check_availability: true # Verify data availability
  availability_sample_size: 1000

# --------------------------------------------------
# Language Datasets (7TB total)
# --------------------------------------------------
datasets:
  # FineWeb-Edu: High-quality educational web content
  - name: HuggingFaceFW/fineweb-edu
    size_gb: 1500
    text_column: text
    category: language
    description: "Educational web content filtered for quality"

  # FineWeb: General web content
  - name: HuggingFaceFW/fineweb
    size_gb: 2000
    text_column: text
    category: language
    description: "General web crawl data"

  # Wikipedia: Encyclopedia content
  - name: wikimedia/wikipedia
    subset: 20231101.en
    size_gb: 20
    text_column: text
    category: language
    description: "English Wikipedia dump"

  # Books: Literary content
  - name: storytracer/US-PD-Books
    size_gb: 500
    text_column: text
    category: language
    description: "US public domain books"

  # Scientific papers
  - name: togethercomputer/RedPajama-Data-V2
    subset: arxiv
    size_gb: 200
    text_column: text
    category: language
    description: "ArXiv scientific papers"

  # StackExchange Q&A
  - name: HuggingFaceFW/fineweb-edu
    filter:
      column: source
      value: stackexchange
    size_gb: 100
    text_column: text
    category: language
    description: "StackExchange Q&A content"

  # Additional high-quality web content
  - name: allenai/dolma
    subset: v1_6
    size_gb: 2680
    text_column: text
    category: language
    description: "Dolma dataset for language modeling"

# --------------------------------------------------
# Code Datasets (3TB total)
# --------------------------------------------------
  # Python code
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: Python
    size_gb: 750
    text_column: content
    category: code
    description: "Python source code"

  # JavaScript/TypeScript code
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: [JavaScript, TypeScript]
    size_gb: 500
    text_column: content
    category: code
    description: "JavaScript and TypeScript code"

  # Java code
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: Java
    size_gb: 300
    text_column: content
    category: code
    description: "Java source code"

  # C/C++ code
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: [C, C++]
    size_gb: 400
    text_column: content
    category: code
    description: "C and C++ source code"

  # Go code
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: Go
    size_gb: 200
    text_column: content
    category: code
    description: "Go source code"

  # Rust code
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: Rust
    size_gb: 150
    text_column: content
    category: code
    description: "Rust source code"

  # Additional languages
  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: [Ruby, PHP, Swift, Kotlin, Scala]
    size_gb: 700
    text_column: content
    category: code
    description: "Additional programming languages"
```

---

## Schema Reference

### Root Level

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `version` | string | Yes | - | Configuration version (currently "1.0") |
| `output` | object | No | See below | Output configuration |
| `huggingface` | object | No | See below | HuggingFace API configuration |
| `processing` | object | No | See below | Processing configuration |
| `logging` | object | No | See below | Logging configuration |
| `validation` | object | No | See below | Validation configuration |
| `datasets` | array | Yes | - | List of dataset entries |

---

### Output Configuration

Controls where and how output files are written.

```yaml
output:
  path: /output
  format: jsonl
  compression: gzip
  shard_size_gb: 5
  organize_by_category: true
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `path` | string | No | `/output` | Output directory path |
| `format` | string | No | `jsonl` | Output format: `jsonl`, `parquet`, or `arrow` |
| `compression` | string | No | `gzip` | Compression: `none`, `gzip`, or `zstd` |
| `shard_size_gb` | float | No | `5.0` | Maximum size per shard file in GB |
| `organize_by_category` | bool | No | `true` | Create subdirectories by category |

**Output Formats:**

| Format | Extension | Description | Use Case |
|--------|-----------|-------------|----------|
| `jsonl` | `.jsonl` / `.jsonl.gz` | JSON Lines | Universal compatibility |
| `parquet` | `.parquet` | Apache Parquet | Efficient columnar storage |
| `arrow` | `.arrow` | Apache Arrow IPC | Fast in-memory processing |

**Compression Options:**

| Compression | Extension | Ratio | Speed | Description |
|-------------|-----------|-------|-------|-------------|
| `none` | - | 1:1 | Fastest | No compression |
| `gzip` | `.gz` | ~5:1 | Medium | Good balance |
| `zstd` | `.zst` | ~4:1 | Fast | Better for large files |

---

### HuggingFace Configuration

Controls interaction with the HuggingFace Hub.

```yaml
huggingface:
  token_env: HF_TOKEN
  cache_dir: /cache
  timeout: 30
  max_retries: 3
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `token_env` | string | No | `HF_TOKEN` | Environment variable containing HF token |
| `cache_dir` | string | No | `/cache` | Directory for caching metadata |
| `timeout` | int | No | `30` | Request timeout in seconds |
| `max_retries` | int | No | `3` | Number of retry attempts |

**Note:** For gated datasets (like The Stack), you must:
1. Accept the license on HuggingFace
2. Set your token: `export HF_TOKEN="hf_your_token_here"`

---

### Processing Configuration

Controls how data is processed during the build.

```yaml
processing:
  num_workers: 4
  buffer_size_mb: 512
  shuffle_buffer: 10000
  seed: 42
  deduplicate: true
  min_text_length: 100
  max_text_length: 0
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `num_workers` | int | No | `4` | Number of parallel workers |
| `buffer_size_mb` | int | No | `512` | Memory buffer size in MB |
| `shuffle_buffer` | int | No | `10000` | Rows to buffer for shuffling (0 = no shuffle) |
| `seed` | int | No | `42` | Random seed for reproducibility |
| `deduplicate` | bool | No | `true` | Remove duplicate content |
| `min_text_length` | int | No | `100` | Minimum text length in characters |
| `max_text_length` | int | No | `0` | Maximum text length (0 = no limit) |

**Deduplication:**
- Uses xxhash for fast content hashing
- Exact match deduplication (not fuzzy)
- Applied per-dataset, not globally

**Shuffle Buffer:**
- Set to `0` to disable shuffling
- Higher values = better randomization but more memory
- Recommended: 10000-100000 for good randomization

---

### Logging Configuration

Controls logging output and progress reporting.

```yaml
logging:
  level: INFO
  file: /output/datasetforge.log
  progress_interval: 60
  rich_progress: true
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `level` | string | No | `INFO` | Log level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `file` | string | No | `/output/datasetforge.log` | Log file path |
| `progress_interval` | int | No | `60` | Seconds between progress updates |
| `rich_progress` | bool | No | `true` | Use rich progress bars (if available) |

---

### Validation Configuration

Controls pre-build validation behavior.

```yaml
validation:
  fail_fast: false
  check_availability: true
  availability_sample_size: 1000
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `fail_fast` | bool | No | `false` | Stop on first validation error |
| `check_availability` | bool | No | `true` | Sample datasets to verify availability |
| `availability_sample_size` | int | No | `1000` | Number of rows to sample |

---

### Dataset Entries

Each dataset entry specifies a source dataset and how much data to extract.

```yaml
datasets:
  - name: bigcode/the-stack-v2
    subset: null
    split: train
    filter:
      column: language
      value: Python
    size_gb: 750
    text_column: content
    category: code
    description: "Python source code from The Stack"
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `name` | string | Yes | - | HuggingFace dataset identifier |
| `subset` | string | No | `null` | Dataset subset/configuration name |
| `split` | string | No | `train` | Dataset split to use |
| `filter` | object | No | `null` | Filter configuration |
| `size_gb` | float | Yes | - | Amount of data to extract in GB |
| `text_column` | string | No | `text` | Column containing text content |
| `category` | string | No | `null` | Category for organization |
| `description` | string | No | `null` | Human-readable description |

**Dataset Identifier:**
Each dataset entry generates a unique identifier:
- Simple: `dataset-name`
- With subset: `dataset-name:subset`
- With filter: `dataset-name:filter-value`
- Combined: `dataset-name:subset:filter-value`

---

### Filter Configuration

Filters allow you to select specific subsets of data.

```yaml
filter:
  column: language
  value: Python
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `column` | string | Yes | - | Column name to filter on |
| `value` | string/list | Conditional | - | Exact value(s) to match |
| `min` | float | Conditional | - | Minimum value (inclusive) |
| `max` | float | Conditional | - | Maximum value (inclusive) |

**Rules:**
- Must specify either `value` OR `min`/`max`, not both
- `value` can be a single value or a list (OR matching)
- `min` and `max` can be used together or separately

---

## Size Specification

DatasetForge uses **direct size specification** - you specify exactly how many gigabytes you want from each dataset.

### How It Works

1. **You specify**: `size_gb: 750` (want 750 GB of Python code)
2. **DatasetForge streams**: Data is streamed from HuggingFace
3. **Counting bytes**: Text content is measured in UTF-8 bytes
4. **Stops at target**: Streaming stops when target size is reached

### Size Calculation

```
Total Dataset Size = Sum of all dataset size_gb values

Example:
  fineweb-edu:  1500 GB
  the-stack:     750 GB
  wikipedia:      20 GB
  ─────────────────────
  Total:        2270 GB
```

### Tips

- **Round numbers**: Use round GB values for easier planning
- **Buffer space**: Ensure output storage has 10-20% extra space
- **Compression**: Compressed output is typically 3-5x smaller
- **Validation**: DatasetForge warns if requested size exceeds available data

---

## Category Organization

When `organize_by_category: true`, output is organized into subdirectories:

```
/output/
├── language/
│   ├── fineweb-edu/
│   │   ├── shard-00000.jsonl.gz
│   │   ├── shard-00001.jsonl.gz
│   │   └── ...
│   ├── wikipedia_20231101.en/
│   │   └── shard-00000.jsonl.gz
│   └── ...
├── code/
│   ├── the-stack-v2_Python/
│   │   ├── shard-00000.jsonl.gz
│   │   └── ...
│   ├── the-stack-v2_JavaScript_TypeScript/
│   │   └── ...
│   └── ...
├── manifest.json
├── checksums.sha256
└── datasetforge.log
```

---

## Filter Examples

### Single Value Filter

Filter for Python code only:

```yaml
- name: bigcode/the-stack-v2
  filter:
    column: language
    value: Python
  size_gb: 750
```

### Multi-Value Filter (OR)

Filter for JavaScript OR TypeScript:

```yaml
- name: bigcode/the-stack-v2
  filter:
    column: language
    value: [JavaScript, TypeScript]
  size_gb: 500
```

### Range Filter

Filter by quality score:

```yaml
- name: some/scored-dataset
  filter:
    column: quality_score
    min: 0.8
    max: 1.0
  size_gb: 100
```

### Min-Only Range

Filter for high-quality content:

```yaml
- name: some/scored-dataset
  filter:
    column: edu_score
    min: 3.0
  size_gb: 500
```

---

## Environment Variables

DatasetForge respects these environment variables:

| Variable | Description | Example |
|----------|-------------|---------|
| `HF_TOKEN` | HuggingFace authentication token | `hf_abc123...` |
| `DATASETFORGE_CONFIG` | Default config file path | `/config/datasetforge.yaml` |
| `DATASETFORGE_OUTPUT_PATH` | Override output path | `/mnt/data/output` |
| `DATASETFORGE_CACHE_PATH` | Override cache path | `/mnt/cache` |
| `DATASETFORGE_LOG_LEVEL` | Override log level | `DEBUG` |
| `DATASETFORGE_NUM_WORKERS` | Override worker count | `8` |
| `DATASETFORGE_MEMORY_LIMIT` | Memory limit for container | `16g` |

**Docker environment example:**

```bash
docker run \
  -e HF_TOKEN="hf_your_token" \
  -e DATASETFORGE_LOG_LEVEL="DEBUG" \
  -e DATASETFORGE_NUM_WORKERS="8" \
  -v ./config.yaml:/config.yaml:ro \
  -v /mnt/data:/output \
  datasetforge:latest
```

---

## See Also

- [USAGE.md](USAGE.md) - Usage guide and examples
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - Common issues and solutions
- [README.md](../README.md) - Project overview