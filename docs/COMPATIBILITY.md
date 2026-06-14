# DatasetForge Compatibility Guide

This document details compatibility issues with the `datasets` library version 4.x and provides guidance on selecting compatible datasets.

**Datasets Library Version Tested:** 4.4.2  
**Last Updated:** 2026-01-15

---

## Table of Contents

1. [Overview](#overview)
2. [The Python Loading Script Problem](#the-python-loading-script-problem)
3. [Datasets That DON'T Work](#datasets-that-dont-work)
4. [Datasets That DO Work](#datasets-that-do-work)
5. [Migration Guide](#migration-guide)
6. [How to Check Compatibility](#how-to-check-compatibility)
7. [Common Compatibility Errors](#common-compatibility-errors)

---

## Overview

The `datasets` library version 4.x introduced a breaking change: **Python loading scripts are no longer supported**. Many popular datasets on HuggingFace were built using these loading scripts and are now incompatible.

When you encounter an error like:
```
Dataset scripts are no longer supported, but found <dataset_name>.py
```

This means the dataset uses a Python loading script and cannot be used with datasets 4.x.

### Impact on DatasetForge

The original DatasetForge configuration had 28 datasets. After compatibility testing:
- **27 failed** on first validation
- **22 final datasets** pass validation after replacements

---

## The Python Loading Script Problem

### What Are Loading Scripts?

Loading scripts are Python files (e.g., `wikipedia.py`, `pg19.py`) that define how to download and process a dataset. They were the original way to create HuggingFace datasets.

### Why Were They Deprecated?

1. **Security concerns** - Loading scripts can execute arbitrary code
2. **Maintenance burden** - Scripts break when dependencies change
3. **Performance issues** - Scripts are slower than native formats
4. **Reproducibility** - Script behavior can change over time

### The Solution: Parquet Format

Datasets should now use Parquet format, which is:
- Faster to load
- More secure (no code execution)
- More reliable (static data files)
- Better compressed

---

## Datasets That DON'T Work

### Python Loading Script Errors

| Dataset | Error | Loading Script |
|---------|-------|----------------|
| `wikipedia` | Dataset scripts are no longer supported | `wikipedia.py` |
| `pg19` | Dataset scripts are no longer supported | `pg19.py` |
| `allenai/peS2o` | Dataset scripts are no longer supported | `peS2o.py` |
| `togethercomputer/RedPajama-Data-1T` | Dataset scripts are no longer supported | `RedPajama-Data-1T.py` |
| `EleutherAI/proof-pile-2` | Dataset scripts are no longer supported | `proof-pile-2.py` |
| `scientific_papers` | Dataset scripts are no longer supported | Loading script |
| `bookcorpus` | Often unavailable/gated | May use loading script |

### trust_remote_code Errors

| Dataset | Error |
|---------|-------|
| `allenai/c4` | Dataset requires trust_remote_code but encountered compatibility issue |

### Metadata-Only Datasets

| Dataset | Error | Issue |
|---------|-------|-------|
| `bigcode/the-stack-v2` | Text column 'content' not found | Contains only metadata (blob_id, content_id, path, etc.) - no actual source code |

**Available columns in the-stack-v2:**
```
blob_id, directory_id, path, content_id, detected_licenses, license_type,
repo_name, snapshot_id, revision_id, branch_name, visit_date, revision_date,
committer_date, github_id, star_events_count, fork_events_count, gha_license_id,
gha_event_created_at, gha_created_at, gha_language, src_encoding, language,
is_vendor, is_generated, length_bytes, extension
```

Note: There is NO `content` column with actual source code!

---

## Datasets That DO Work

### Language Datasets (Parquet Format)

| Dataset | Format | Notes |
|---------|--------|-------|
| `HuggingFaceFW/fineweb-edu` | Parquet | ✅ Excellent - 7,252 GB available |
| `HuggingFaceFW/fineweb` | Parquet | ✅ Excellent - 87,755 GB available |
| `wikimedia/wikipedia` | Parquet | ✅ Use this instead of `wikipedia` |
| `Skylion007/openwebtext` | Parquet | ✅ Use this instead of `openwebtext2` |
| `HuggingFaceH4/stack-exchange-preferences` | Parquet | ✅ Works well |
| `ccdv/arxiv-summarization` | Parquet | ✅ Small but works (7 GB) |
| `open-web-math/open-web-math` | Parquet | ✅ Works well (52 GB) |

### Code Datasets (Parquet Format)

| Dataset | Format | Notes |
|---------|--------|-------|
| `bigcode/starcoderdata` | Parquet | ✅ Use `data_dir` to select languages |

**StarCoderData contains actual source code** in the `content` column, unlike the-stack-v2.

---

## Migration Guide

### Wikipedia

```yaml
# ❌ OLD - Does NOT work
- name: wikipedia
  subset: "20231101.en"
  split: train
  size_gb: 80
  text_column: text

# ✅ NEW - Works
- name: wikimedia/wikipedia
  subset: "20231101.en"
  split: train
  size_gb: 18  # Reduced to match availability
  text_column: text
```

### Code Datasets

```yaml
# ❌ OLD - Does NOT work (metadata only)
- name: bigcode/the-stack-v2
  split: train
  filter:
    column: language
    value: Python
  size_gb: 750
  text_column: content

# ✅ NEW - Works (actual code)
- name: bigcode/starcoderdata
  data_dir: python  # Use data_dir, not filter
  split: train
  size_gb: 750
  text_column: content
```

### OpenWebText

```yaml
# ❌ OLD - May not work
- name: openwebtext2
  split: train
  size_gb: 65
  text_column: text

# ✅ NEW - Works
- name: Skylion007/openwebtext
  split: train
  size_gb: 35  # Reduced to match availability
  text_column: text
```

### Books (pg19)

```yaml
# ❌ OLD - Does NOT work
- name: pg19
  split: train
  size_gb: 30
  text_column: text

# ✅ NEW - No direct replacement
# Absorb into FineWeb or use alternative book datasets
```

### Scientific Papers

```yaml
# ❌ OLD - Does NOT work
- name: scientific_papers
  subset: arxiv
  split: train
  size_gb: 100
  text_column: article

# ✅ NEW - Limited replacement available
- name: ccdv/arxiv-summarization
  split: train
  size_gb: 7  # Only 7 GB available
  text_column: article
```

### C4 Web Crawl

```yaml
# ❌ OLD - Does NOT work
- name: allenai/c4
  subset: en
  split: train
  size_gb: 1760
  text_column: text

# ✅ NEW - Use FineWeb instead
- name: HuggingFaceFW/fineweb
  split: train
  size_gb: 4825  # Absorb C4's allocation
  text_column: text
```

---

## How to Check Compatibility

### Method 1: DatasetForge Validation

```powershell
datasetforge --config your-config.yaml --validate-only
```

Look for:
- ✅ `Validation PASSED` - Dataset is compatible
- ❌ `Dataset scripts are no longer supported` - Not compatible
- ❌ `trust_remote_code compatibility issue` - Not compatible
- ❌ `Text column not found` - Wrong column or metadata-only dataset

### Method 2: Check HuggingFace Dataset Page

1. Go to the dataset page on HuggingFace
2. Look at the "Files and versions" tab
3. Check for:
   - ✅ `.parquet` files - Compatible
   - ❌ `.py` files (e.g., `wikipedia.py`) - NOT compatible

### Method 3: Python Check

```python
from datasets import load_dataset_builder

try:
    builder = load_dataset_builder("dataset_name")
    print("✅ Compatible")
except Exception as e:
    if "Dataset scripts are no longer supported" in str(e):
        print("❌ Uses Python loading script - NOT compatible")
    else:
        print(f"❌ Error: {e}")
```

---

## Common Compatibility Errors

### Error 1: Dataset scripts are no longer supported

```
Failed to load dataset builder: Dataset scripts are no longer supported, but found <name>.py
```

**Cause:** The dataset uses a Python loading script.

**Solution:** Find a Parquet-based alternative or remove the dataset.

**Known datasets with this error:**
- wikipedia → use wikimedia/wikipedia
- pg19 → no replacement, remove
- allenai/peS2o → no replacement, remove
- EleutherAI/proof-pile-2 → no replacement, remove
- togethercomputer/RedPajama-Data-1T → no replacement, remove

---

### Error 2: trust_remote_code compatibility issue

```
Dataset requires trust_remote_code but encountered compatibility issue
```

**Cause:** The dataset requires `trust_remote_code=True` but has compatibility issues.

**Solution:** Find an alternative dataset.

**Known datasets with this error:**
- allenai/c4 → use HuggingFaceFW/fineweb

---

### Error 3: Text column not found

```
Text column 'content' not found. Available columns: ['blob_id', 'directory_id', ...]
```

**Cause:** Either:
1. Wrong `text_column` specified in config
2. Dataset is metadata-only (like the-stack-v2)

**Solution:**
1. Check available columns in error message
2. Update `text_column` in config
3. If metadata-only, use different dataset

**Known datasets with this error:**
- bigcode/the-stack-v2 → use bigcode/starcoderdata

---

### Error 4: Insufficient data available

```
Insufficient data: requested X GB, but only Y GB available
```

**Cause:** Requested more data than exists in the dataset.

**Solution:** Reduce `size_gb` to match or be less than available size.

**Known datasets with this issue:**
- wikimedia/wikipedia:en (18.81 GB available)
- wikimedia/wikipedia:de (8.96 GB available)
- wikimedia/wikipedia:fr (7.51 GB available)
- Skylion007/openwebtext (37.04 GB available)
- ccdv/arxiv-summarization (7.11 GB available)
- open-web-math/open-web-math (52.76 GB available)

---

### Warning: trust_remote_code deprecation (Cosmetic)

```
`trust_remote_code` is not supported anymore.
Please check that the Hugging Face dataset 'bigcode/starcoderdata' isn't based on a loading script...
```

**Cause:** The datasets library shows this warning during validation.

**Impact:** None - DatasetForge handles this gracefully by retrying without the parameter.

**Solution:** No action needed. This is cosmetic only.

---

## Recommended Dataset Sources

For maximum compatibility, prefer datasets from these sources:

| Source | URL | Notes |
|--------|-----|-------|
| HuggingFace Official | `HuggingFaceFW/*` | High quality, Parquet format |
| Wikimedia | `wikimedia/*` | Official Wikipedia dumps in Parquet |
| BigCode | `bigcode/starcoderdata` | Actual code content, use `data_dir` |
| Allen AI | Some datasets work | Check individually |

### Avoid These Patterns

- Datasets with `.py` files in their repository
- Datasets that haven't been updated since 2023
- Datasets that require `trust_remote_code=True`
- Datasets described as "metadata" or "index"

---

## Future Compatibility

As the HuggingFace ecosystem evolves, more datasets may be converted to Parquet format. Periodically check:

1. The HuggingFace dataset page for format updates
2. DatasetForge validation for new compatibility issues
3. The datasets library changelog for breaking changes

When new Parquet versions of datasets become available, they can be added to the DatasetForge configuration.