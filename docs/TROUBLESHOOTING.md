# DatasetForge Troubleshooting Guide

This guide covers all error types encountered during DatasetForge development and validation, along with their solutions.

**Last Updated:** 2026-01-15

---

## Table of Contents

1. [Validation Errors](#validation-errors)
2. [Configuration Errors](#configuration-errors)
3. [Authentication Errors](#authentication-errors)
4. [Runtime Errors](#runtime-errors)
5. [Windows-Specific Issues](#windows-specific-issues)
6. [Performance Issues](#performance-issues)
7. [Cosmetic Warnings](#cosmetic-warnings)

---

## Validation Errors

### Error: Dataset scripts are no longer supported

**Full Error:**
```
Failed to load dataset builder: Dataset scripts are no longer supported, but found <dataset_name>.py
```

**Cause:**  
The dataset uses a Python loading script, which is not supported in datasets library 4.x.

**Affected Datasets:**
- `wikipedia` (wikipedia.py)
- `pg19` (pg19.py)
- `allenai/peS2o` (peS2o.py)
- `togethercomputer/RedPajama-Data-1T` (RedPajama-Data-1T.py)
- `EleutherAI/proof-pile-2` (proof-pile-2.py)
- `scientific_papers`
- `bookcorpus`

**Solution:**

1. Replace with Parquet-based alternative if available:
   ```yaml
   # Instead of: wikipedia
   # Use: wikimedia/wikipedia
   
   - name: wikimedia/wikipedia
     subset: "20231101.en"
     split: train
     size_gb: 18
     text_column: text
   ```

2. If no alternative exists, remove the dataset and redistribute its size allocation to other datasets.

**See Also:** [COMPATIBILITY.md](COMPATIBILITY.md) for full migration guide.

---

### Error: trust_remote_code compatibility issue

**Full Error:**
```
Dataset requires trust_remote_code but encountered compatibility issue. Try updating the datasets library: pip install --upgrade datasets
```

**Cause:**  
The dataset requires `trust_remote_code=True` but has compatibility issues with datasets 4.x.

**Affected Datasets:**
- `allenai/c4`

**Solution:**

Remove the dataset and use an alternative:
```yaml
# Instead of: allenai/c4
# Use: HuggingFaceFW/fineweb

- name: HuggingFaceFW/fineweb
  split: train
  size_gb: 4825
  text_column: text
```

---

### Error: Text column not found

**Full Error:**
```
Text column 'content' not found. Available columns: ['blob_id', 'directory_id', 'path', 'content_id', ...]
```

**Cause:**  
Either:
1. The specified `text_column` doesn't exist in the dataset
2. The dataset is metadata-only (contains references but not actual content)

**Affected Datasets:**
- `bigcode/the-stack-v2` - Metadata only, no actual source code

**Solution:**

1. **Check available columns** in the error message
2. **Update text_column** if wrong column specified:
   ```yaml
   # Some datasets use different column names:
   text_column: article    # for arxiv-summarization
   text_column: question   # for stack-exchange-preferences
   text_column: content    # for starcoderdata
   ```

3. **Use different dataset** if metadata-only:
   ```yaml
   # Instead of: bigcode/the-stack-v2
   # Use: bigcode/starcoderdata with data_dir
   
   - name: bigcode/starcoderdata
     data_dir: python
     split: train
     size_gb: 750
     text_column: content
   ```

---

### Error: Insufficient data available

**Full Error:**
```
Insufficient data: requested X GB, but only Y GB available
```

**Cause:**  
The `size_gb` in the config exceeds the actual data available in the dataset.

**Affected Datasets:**
| Dataset | Requested | Available |
|---------|-----------|-----------|
| wikimedia/wikipedia:en | 80 GB | 18.81 GB |
| wikimedia/wikipedia:de | 20 GB | 8.96 GB |
| wikimedia/wikipedia:fr | 20 GB | 7.51 GB |
| Skylion007/openwebtext | 40 GB | 37.04 GB |
| ccdv/arxiv-summarization | 200 GB | 7.11 GB |
| open-web-math/open-web-math | 400 GB | 52.76 GB |

**Solution:**

Reduce `size_gb` to match or be less than available size:
```yaml
# Before (fails)
- name: wikimedia/wikipedia
  subset: "20231101.en"
  size_gb: 80  # Too much!

# After (works)
- name: wikimedia/wikipedia
  subset: "20231101.en"
  size_gb: 18  # Matches availability
```

---

## Configuration Errors

### Error: Invalid YAML syntax

**Symptoms:**
- Config file fails to load
- "yaml.scanner.ScannerError" or similar

**Common Causes:**

1. **Incorrect indentation:**
   ```yaml
   # ❌ Wrong
   datasets:
   - name: dataset1
     size_gb: 100
   
   # ✅ Correct
   datasets:
     - name: dataset1
       size_gb: 100
   ```

2. **Missing quotes around values with special characters:**
   ```yaml
   # ❌ Wrong
   subset: 20231101.en
   
   # ✅ Correct
   subset: "20231101.en"
   ```

3. **Tab characters instead of spaces:**
   - YAML requires spaces, not tabs
   - Configure your editor to use spaces

**Solution:**

Use a YAML validator or linter:
```powershell
pip install yamllint
yamllint config.example.yaml
```

---

### Error: Missing required field

**Symptoms:**
```
KeyError: 'name'
# or
ValidationError: 'size_gb' is a required field
```

**Cause:**  
A required field is missing from a dataset entry.

**Required Fields:**
- `name` - HuggingFace dataset identifier
- `size_gb` - Target size in gigabytes

**Solution:**

Ensure all required fields are present:
```yaml
datasets:
  - name: HuggingFaceFW/fineweb-edu  # Required
    split: train                      # Optional, defaults to "train"
    size_gb: 2000                     # Required
    text_column: text                 # Optional, defaults to "text"
    category: language                # Optional
```

---

### Error: Invalid output path

**Symptoms:**
```
FileNotFoundError: [Errno 2] No such file or directory: './output'
# or
PermissionError: [Errno 13] Permission denied
```

**Cause:**
1. Output directory doesn't exist
2. Insufficient permissions
3. Drive not mounted

**Solution:**

1. **Create directory if it doesn't exist:**
   ```powershell
   mkdir ./output
   ```

2. **Check drive is mounted:**
   ```powershell
   dir D:\
   ```

3. **Check permissions:**
   - Run PowerShell as Administrator if needed
   - Ensure write permissions on external drive

---

## Authentication Errors

### Error: GatedRepoError

**Full Error:**
```
GatedRepoError: Access to dataset 'bigcode/starcoderdata' is restricted
```

**Cause:**  
The dataset requires authentication and license acceptance.

**Affected Datasets:**
- `bigcode/starcoderdata`

**Solution:**

1. **Create HuggingFace account** at https://huggingface.co

2. **Accept the license:**
   - Visit https://huggingface.co/datasets/bigcode/starcoderdata
   - Click "Access repository" or "Agree and access"

3. **Create access token:**
   - Go to https://huggingface.co/settings/tokens
   - Create new token with "read" permissions

4. **Add token to .env file:**
   ```
   HF_TOKEN=hf_your_token_here
   ```

5. **Verify token is loaded:**
   ```
   ✓ Loaded .env file (HF_TOKEN detected)
   ```

---

### Error: Invalid token

**Full Error:**
```
HTTPError: 401 Client Error: Unauthorized
```

**Cause:**  
The HF_TOKEN is invalid, expired, or doesn't have correct permissions.

**Solution:**

1. **Generate new token** at https://huggingface.co/settings/tokens
2. **Update .env file** with new token
3. **Ensure token has "read" permissions**

---

## Runtime Errors

### Error: Out of memory

**Symptoms:**
```
MemoryError
# or
RuntimeError: CUDA out of memory
# or system becomes unresponsive
```

**Cause:**  
Buffer size or shuffle buffer too large for available RAM.

**Solution:**

Reduce memory settings in config:
```yaml
processing:
  buffer_size_mb: 256     # Reduce from 512
  shuffle_buffer: 5000    # Reduce from 10000
  num_workers: 2          # Reduce from 4
```

---

### Error: Connection timeout

**Full Error:**
```
ConnectionError: HTTPSConnectionPool(host='huggingface.co', port=443): Read timed out
```

**Cause:**  
Network issues or HuggingFace servers are slow/unavailable.

**Solution:**

1. **Increase timeout:**
   ```yaml
   huggingface:
     timeout: 60  # Increase from 30
     max_retries: 5  # Increase from 3
   ```

2. **Check network connection**

3. **Try again later** if HuggingFace is experiencing issues

---

### Error: Disk full

**Full Error:**
```
OSError: [Errno 28] No space left on device
```

**Cause:**  
Output drive doesn't have enough free space.

**Solution:**

1. **Check available space:**
   ```powershell
   Get-PSDrive D
   ```

2. **Ensure sufficient space:**
   - 10TB uncompressed dataset → ~3TB compressed with gzip
   - Recommend 12TB+ free space

3. **Clean up previous runs:**
   ```powershell
   Remove-Item -Recurse ./output\*
   ```

---

## Windows-Specific Issues

### Warning: Symlinks not supported

**Full Warning:**
```
UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them
```

**Cause:**  
Windows doesn't support symlinks without Developer Mode or admin privileges.

**Impact:**  
None - this is cosmetic. Caching will work but use more disk space.

**Solution (Optional):**

1. **Enable Developer Mode:**
   - Settings → Update & Security → For developers → Developer mode

2. **Or suppress warning:**
   Add to .env file:
   ```
   HF_HUB_DISABLE_SYMLINKS_WARNING=1
   ```

---

### Error: Socket operation error

**Full Error:**
```
'[WinError 10038] An operation was attempted on something that is not a socket' thrown while requesting GET https://huggingface.co/...
Retrying in 1s [Retry 1/5].
```

**Cause:**  
Windows socket cleanup timing issue after build completion.

**Impact:**  
None - this occurs AFTER all data is written successfully.

**Solution:**  
No action needed. This is cosmetic and doesn't affect the build.

---

### Error: Path too long

**Full Error:**
```
FileNotFoundError: [WinError 3] The system cannot find the path specified
```

**Cause:**  
Windows has a 260 character path limit by default.

**Solution:**

1. **Use shorter output path:**
   ```yaml
   output:
     path: D:\data  # Instead of D:\very\long\path\name\here
   ```

2. **Or enable long paths in Windows:**
   - Run as Administrator:
   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
   ```

---

## Performance Issues

### Issue: Very slow download speeds

**Symptoms:**
- Progress shows < 1 MB/s
- ETA is many days

**Possible Causes:**

1. **Network throttling** by ISP or HuggingFace
2. **Small files** causing high overhead
3. **Single-threaded downloading**

**Solutions:**

1. **Increase workers:**
   ```yaml
   processing:
     num_workers: 8  # Increase from 4
   ```

2. **Check network:**
   - Test speed at speedtest.net
   - Try different time of day

3. **Use wired connection** instead of WiFi

---

### Issue: High memory usage

**Symptoms:**
- System becomes slow
- Other applications unresponsive
- Swap/page file usage high

**Solution:**

Reduce memory settings:
```yaml
processing:
  buffer_size_mb: 256
  shuffle_buffer: 5000
  num_workers: 2
```

---

## Cosmetic Warnings

These warnings can be safely ignored and don't affect the build:

### Warning: trust_remote_code deprecation

```
`trust_remote_code` is not supported anymore.
Please check that the Hugging Face dataset 'bigcode/starcoderdata' isn't based on a loading script...
```

**Impact:** None - DatasetForge handles this by retrying without the parameter.

---

### Warning: Available data close to requested size

```
WARNING: Available data (18.81 GB) is close to requested size (18.00 GB)
```

**Impact:** Low - the build will proceed but may exhaust the dataset before reaching target. Deduplication may reduce actual content slightly.

---

### Warning: Verification size mismatch

```
WARNING: Output size is 34.2% of expected size. Some data may not have been processed.
```

**Impact:** None - this compares compressed (gzip) file sizes to uncompressed targets. The actual data written is correct.

**Note:** This is a known cosmetic issue in `datasetforge/main.py` `_run_verification_phase()`.

---

## Quick Diagnostic Commands

### Check config syntax:
```powershell
datasetforge --config config.example.yaml --validate-only
```

### Check HuggingFace authentication:
```python
from huggingface_hub import HfApi
api = HfApi()
print(api.whoami())  # Should show your username
```

### Check disk space:
```powershell
Get-PSDrive D
```

### Check dataset availability:
```python
from datasets import load_dataset_builder
builder = load_dataset_builder("wikimedia/wikipedia", "20231101.en")
print(builder.info)
```

---

## Getting Help

If you encounter an error not covered in this guide:

1. **Check the log file:** `./output\datasetforge.log`
2. **Run with DEBUG logging:**
   ```yaml
   logging:
     level: DEBUG
   ```
3. **Check HuggingFace dataset page** for known issues
4. **Search HuggingFace forums** for similar errors