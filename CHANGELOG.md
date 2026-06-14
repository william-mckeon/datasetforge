# Changelog

All notable changes to the DatasetForge configuration and project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] - 2026-01-15

### Summary

This release represents a complete validation and compatibility overhaul of the DatasetForge dataset configuration. The original configuration had 28 datasets with 27 failing validation. After extensive testing and iteration, the final configuration has 22 datasets with 100% validation pass rate.

**Final Result: 22/22 datasets validated successfully**

---

### Added

#### New Scientific/Math Datasets
- `ccdv/arxiv-summarization` (7 GB) - arXiv papers for math, CS, physics reasoning
- `open-web-math/open-web-math` (50 GB) - Mathematical web content for code reasoning

#### New Documentation
- `docs/DATASETS.md` - Complete documentation of all 22 validated datasets
- `docs/COMPATIBILITY.md` - Datasets library 4.x compatibility guide
- `docs/TROUBLESHOOTING.md` - Comprehensive troubleshooting guide
- `docs/VALIDATION-REPORT.md` - Final validation results report
- `docs/USAGE.md` - Guide for accessing and using created datasets
- `CHANGELOG.md` - This file

---

### Changed

#### Wikipedia Datasets
| Original | Replacement | Reason |
|----------|-------------|--------|
| `wikipedia:20231101.en` (80 GB) | `wikimedia/wikipedia:20231101.en` (18 GB) | Original uses Python loading script (wikipedia.py) not supported in datasets 4.x. Size reduced to match actual availability (18.81 GB). |
| `wikipedia:20231101.de` (20 GB) | `wikimedia/wikipedia:20231101.de` (8 GB) | Same reason. Size reduced to match availability (8.96 GB). |
| `wikipedia:20231101.fr` (20 GB) | `wikimedia/wikipedia:20231101.fr` (7 GB) | Same reason. Size reduced to match availability (7.51 GB). |

#### Code Datasets
| Original | Replacement | Reason |
|----------|-------------|--------|
| `bigcode/the-stack-v2` (all languages) | `bigcode/starcoderdata` with `data_dir` | The Stack v2 is METADATA ONLY - does not contain actual source code content. Only has columns like `blob_id`, `content_id`, `path` but no `content` column with actual code. StarCoderData contains actual source code in the `content` column. |

#### OpenWebText
| Original | Replacement | Reason |
|----------|-------------|--------|
| `openwebtext2` (40 GB) | `Skylion007/openwebtext` (35 GB) | Original may use Python loading scripts. Size reduced to match availability (37.04 GB). |

#### FineWeb
| Original | Updated | Reason |
|----------|---------|--------|
| `HuggingFaceFW/fineweb` (3,000 GB) | `HuggingFaceFW/fineweb` (4,825 GB) | Increased to absorb slack from removed/reduced datasets. 87,755.2 GB available. |

---

### Removed

#### Datasets Using Python Loading Scripts (datasets 4.x incompatible)

| Dataset | Size | Error |
|---------|------|-------|
| `pg19` | 30 GB | `Dataset scripts are no longer supported, but found pg19.py` |
| `allenai/c4:en` | 1,760 GB | `trust_remote_code compatibility issue` |
| `allenai/peS2o` | 500 GB | `Dataset scripts are no longer supported, but found peS2o.py` |
| `togethercomputer/RedPajama-Data-1T:arxiv` | 400 GB | `Dataset scripts are no longer supported, but found RedPajama-Data-1T.py` |
| `EleutherAI/proof-pile-2` | 382 GB | `Dataset scripts are no longer supported, but found proof-pile-2.py` |

#### Datasets with Other Issues

| Dataset | Size | Error |
|---------|------|-------|
| `bookcorpus` | 50 GB | Often unavailable/gated, may use Python scripts |
| `scientific_papers:arxiv` | 100 GB | Uses Python loading scripts |
| `togethercomputer/RedPajama-Data-V2` | 4,860 GB | Filter column may not work as expected |

---

### Slack Redistribution

#### Round 1 - Initial Fixes

| Source | Action | Slack Created |
|--------|--------|---------------|
| wikimedia/wikipedia:en | Reduced 80→18 GB | 62 GB |
| wikimedia/wikipedia:de | Reduced 20→8 GB | 12 GB |
| wikimedia/wikipedia:fr | Reduced 20→7 GB | 13 GB |
| Skylion007/openwebtext | Reduced 40→35 GB | 5 GB |
| pg19 | Removed | 30 GB |
| allenai/c4 | Removed | 1,760 GB |
| **Subtotal** | | **1,882 GB** |

#### Round 2 - Scientific Dataset Fixes

| Source | Action | Slack Created |
|--------|--------|---------------|
| allenai/peS2o | Removed | 500 GB |
| togethercomputer/RedPajama-Data-1T:arxiv | Removed | 400 GB |
| EleutherAI/proof-pile-2 | Removed | 382 GB |
| ccdv/arxiv-summarization | Reduced 200→7 GB | 193 GB |
| open-web-math/open-web-math | Reduced 400→50 GB | 350 GB |
| **Subtotal** | | **1,825 GB** |

#### Slack Absorption

| Absorbing Dataset | Original Size | Added Slack | Final Size |
|-------------------|---------------|-------------|------------|
| HuggingFaceFW/fineweb | 3,000 GB | +1,825 GB | 4,825 GB |

**Note:** Scientific datasets kept (ccdv/arxiv-summarization: 7 GB, open-web-math: 50 GB) = 57 GB, so net slack absorbed by FineWeb = 1,825 GB.

---

### Configuration Changes

#### Output Configuration
```yaml
output:
  path: ./output          # External 12TB HDD
  format: jsonl
  compression: gzip
  shard_size_gb: 5
  organize_by_category: true
```

#### Logging Configuration
```yaml
logging:
  level: INFO                      # Changed from DEBUG for production
  file: ./output\datasetforge.log
  progress_interval: 300           # 5 minutes for production
  rich_progress: true
```

---

### Validation History

| Date | Config Version | Datasets | Passed | Failed |
|------|----------------|----------|--------|--------|
| 2026-01-15 | Original | 28 | 1 | 27 |
| 2026-01-15 | Round 1 fixes | 22 | 16 | 6 |
| 2026-01-15 | Round 2 fixes | 25 | 20 | 5 |
| 2026-01-15 | Final | 22 | 22 | 0 |

---

### Final Dataset Composition

#### Language Datasets (7,000 GB - 70%)

| Dataset | Size | Percentage |
|---------|------|------------|
| HuggingFaceFW/fineweb-edu | 2,000 GB | 20.0% |
| HuggingFaceFW/fineweb | 4,825 GB | 48.3% |
| wikimedia/wikipedia (en/de/fr) | 33 GB | 0.3% |
| Skylion007/openwebtext | 35 GB | 0.4% |
| HuggingFaceH4/stack-exchange-preferences | 50 GB | 0.5% |
| ccdv/arxiv-summarization | 7 GB | 0.1% |
| open-web-math/open-web-math | 50 GB | 0.5% |

#### Code Datasets (3,000 GB - 30%)

| Dataset | Size | Percentage |
|---------|------|------------|
| bigcode/starcoderdata:python | 750 GB | 25.0% |
| bigcode/starcoderdata:javascript | 400 GB | 13.3% |
| bigcode/starcoderdata:typescript | 200 GB | 6.7% |
| bigcode/starcoderdata:java | 360 GB | 12.0% |
| bigcode/starcoderdata:c | 180 GB | 6.0% |
| bigcode/starcoderdata:cpp | 180 GB | 6.0% |
| bigcode/starcoderdata:go | 240 GB | 8.0% |
| bigcode/starcoderdata:rust | 240 GB | 8.0% |
| bigcode/starcoderdata:c-sharp | 150 GB | 5.0% |
| bigcode/starcoderdata:php | 90 GB | 3.0% |
| bigcode/starcoderdata:ruby | 90 GB | 3.0% |
| bigcode/starcoderdata:shell | 60 GB | 2.0% |
| bigcode/starcoderdata:sql | 60 GB | 2.0% |

---

### Test Builds

#### Test Build 1 - Local Output (config-test.yaml)
- **Date:** 2026-01-15
- **Output:** `./output-test`
- **Target:** 0.15 GB (0.1 GB language + 0.05 GB code)
- **Result:** SUCCESS
  - 213,586 rows written
  - 167.5 MB total (104% of target)
  - 30,779 duplicates removed
  - 5 shards created
  - No socket errors

#### Test Build 2 - External HDD (config-test.yaml)
- **Date:** 2026-01-15
- **Output:** `./output`
- **Target:** 0.15 GB
- **Result:** SUCCESS
  - Confirmed external HDD write capability
  - All files created correctly
  - Log file written to external drive

---

### Known Issues

#### Cosmetic Issues (Non-blocking)

1. **Verification Phase Size Warning**
   - Location: `datasetforge/main.py` `_run_verification_phase()`
   - Issue: Compares compressed file sizes to uncompressed targets
   - Impact: Shows misleading "34% of expected size" warning
   - Status: Does not affect build, cosmetic only

2. **trust_remote_code Warnings**
   - Issue: Datasets library 4.x shows deprecation warnings for starcoderdata
   - Impact: None - code handles gracefully by retrying without parameter
   - Status: Cosmetic only

3. **Socket Cleanup Warning on Windows**
   - Issue: `[WinError 10038]` after build completion
   - Impact: None - occurs after all data is written
   - Status: Cosmetic only

---

### Migration Guide

If upgrading from a previous DatasetForge configuration:

1. **Replace Wikipedia datasets:**
   ```yaml
   # Old (doesn't work)
   - name: wikipedia
     subset: "20231101.en"
   
   # New (works)
   - name: wikimedia/wikipedia
     subset: "20231101.en"
   ```

2. **Replace Stack v2 with StarCoderData:**
   ```yaml
   # Old (doesn't work - metadata only)
   - name: bigcode/the-stack-v2
     filter:
       column: language
       value: Python
     text_column: content
   
   # New (works - actual code)
   - name: bigcode/starcoderdata
     data_dir: python
     text_column: content
   ```

3. **Remove incompatible datasets:**
   - pg19
   - allenai/c4
   - bookcorpus
   - scientific_papers
   - allenai/peS2o
   - togethercomputer/RedPajama-Data-1T
   - EleutherAI/proof-pile-2

4. **Adjust sizes to match availability:**
   - Run `datasetforge --config your-config.yaml --validate-only`
   - Check "Available" vs "Requested" in output
   - Reduce sizes that exceed availability

---

### Contributors

- Configuration validation and fixes completed 2026-01-15
- Target: a large-scale corpus training dataset
- Final size: 10TB (7TB language, 3TB code)