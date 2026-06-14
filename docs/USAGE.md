# DatasetForge Dataset Usage Guide

This guide explains how to access, load, and use the datasets created by DatasetForge for training language models.

**Last Updated:** 2026-01-15

---

## Table of Contents

1. [Output Structure](#output-structure)
2. [File Formats](#file-formats)
3. [Loading Data with Python](#loading-data-with-python)
4. [Command Line Tools](#command-line-tools)
5. [Manifest File](#manifest-file)
6. [Checksum Verification](#checksum-verification)
7. [Integration with Training Frameworks](#integration-with-training-frameworks)
8. [Performance Optimization](#performance-optimization)
9. [Common Use Cases](#common-use-cases)

---

## Output Structure

After a successful DatasetForge build, the output directory has the following structure:

```
./output\
├── manifest.json                    # Build metadata and statistics
├── checksums.sha256                 # SHA256 checksums for all shards
├── datasetforge.log                     # Build log file
├── .datasetforge_state.json            # Build state (for resume capability)
│
├── language/                        # Language datasets (70%)
│   ├── HuggingFaceFW_fineweb-edu/
│   │   ├── shard-00000.jsonl.gz
│   │   ├── shard-00001.jsonl.gz
│   │   └── ...
│   ├── HuggingFaceFW_fineweb/
│   │   ├── shard-00000.jsonl.gz
│   │   └── ...
│   ├── wikimedia_wikipedia_20231101.en/
│   │   └── ...
│   ├── wikimedia_wikipedia_20231101.de/
│   │   └── ...
│   ├── wikimedia_wikipedia_20231101.fr/
│   │   └── ...
│   ├── Skylion007_openwebtext/
│   │   └── ...
│   ├── HuggingFaceH4_stack-exchange-preferences/
│   │   └── ...
│   ├── ccdv_arxiv-summarization/
│   │   └── ...
│   └── open-web-math_open-web-math/
│       └── ...
│
└── code/                            # Code datasets (30%)
    ├── bigcode_starcoderdata_python/
    │   ├── shard-00000.jsonl.gz
    │   ├── shard-00001.jsonl.gz
    │   └── ...
    ├── bigcode_starcoderdata_javascript/
    │   └── ...
    ├── bigcode_starcoderdata_typescript/
    │   └── ...
    └── ... (other languages)
```

### Directory Naming Convention

Dataset directories are named using the pattern:
```
{source}_{dataset}_{subset}
```

Where:
- `source` = HuggingFace namespace (e.g., `bigcode`, `HuggingFaceFW`)
- `dataset` = Dataset name
- `subset` = Language/subset if applicable

---

## File Formats

### JSONL (JSON Lines)

Each shard file is in JSONL format - one JSON object per line:

```json
{"text": "This is the first document content..."}
{"text": "This is the second document content..."}
{"text": "This is the third document content..."}
```

### Compression

Files are compressed with gzip (`.jsonl.gz`). Compression ratios are typically 3-5x, meaning:
- 10TB uncompressed → ~2-3TB compressed

### Shard Sizes

Each shard is approximately 5GB uncompressed (configurable via `shard_size_gb`).

---

## Loading Data with Python

### Loading a Single Shard

```python
import gzip
import json

def load_shard(filepath):
    """Load a single gzipped JSONL shard."""
    documents = []
    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
        for line in f:
            doc = json.loads(line)
            documents.append(doc['text'])
    return documents

# Example usage
texts = load_shard(r'./output\language\HuggingFaceFW_fineweb-edu\shard-00000.jsonl.gz')
print(f"Loaded {len(texts)} documents")
print(f"First document preview: {texts[0][:200]}...")
```

### Streaming Large Datasets

For memory efficiency, stream data instead of loading all at once:

```python
import gzip
import json
from pathlib import Path

def stream_dataset(dataset_dir):
    """Stream documents from all shards in a dataset directory."""
    dataset_path = Path(dataset_dir)
    
    # Sort shards numerically
    shard_files = sorted(dataset_path.glob('shard-*.jsonl.gz'))
    
    for shard_file in shard_files:
        with gzip.open(shard_file, 'rt', encoding='utf-8') as f:
            for line in f:
                doc = json.loads(line)
                yield doc['text']

# Example usage
for i, text in enumerate(stream_dataset(r'./output\code\bigcode_starcoderdata_python')):
    if i < 5:
        print(f"Document {i}: {text[:100]}...")
    else:
        break
```

### Loading All Datasets

```python
import gzip
import json
from pathlib import Path

def stream_all_datasets(base_dir, category=None):
    """
    Stream all documents from the DatasetForge output.
    
    Args:
        base_dir: Path to output directory
        category: Optional filter - 'language', 'code', or None for all
    """
    base_path = Path(base_dir)
    
    # Determine which categories to process
    if category:
        categories = [category]
    else:
        categories = ['language', 'code']
    
    for cat in categories:
        cat_path = base_path / cat
        if not cat_path.exists():
            continue
            
        # Iterate through dataset directories
        for dataset_dir in sorted(cat_path.iterdir()):
            if not dataset_dir.is_dir():
                continue
                
            # Iterate through shards
            for shard_file in sorted(dataset_dir.glob('shard-*.jsonl.gz')):
                with gzip.open(shard_file, 'rt', encoding='utf-8') as f:
                    for line in f:
                        doc = json.loads(line)
                        yield {
                            'text': doc['text'],
                            'category': cat,
                            'dataset': dataset_dir.name,
                            'shard': shard_file.name
                        }

# Example: Stream only code
for doc in stream_all_datasets(r'./output', category='code'):
    print(f"[{doc['dataset']}] {doc['text'][:50]}...")
    break
```

### Using with HuggingFace Datasets Library

```python
from datasets import Dataset
import gzip
import json
from pathlib import Path

def load_as_hf_dataset(dataset_dir, max_samples=None):
    """Load DatasetForge output as a HuggingFace Dataset."""
    
    def generate_examples():
        dataset_path = Path(dataset_dir)
        count = 0
        
        for shard_file in sorted(dataset_path.glob('shard-*.jsonl.gz')):
            with gzip.open(shard_file, 'rt', encoding='utf-8') as f:
                for line in f:
                    if max_samples and count >= max_samples:
                        return
                    doc = json.loads(line)
                    yield {'text': doc['text']}
                    count += 1
    
    return Dataset.from_generator(generate_examples)

# Example usage
dataset = load_as_hf_dataset(
    r'./output\language\HuggingFaceFW_fineweb-edu',
    max_samples=10000
)
print(dataset)
print(dataset[0])
```

---

## Command Line Tools

### View Compressed Files (Linux/WSL)

```bash
# View first few lines
zcat shard-00000.jsonl.gz | head -5

# Count documents in a shard
zcat shard-00000.jsonl.gz | wc -l

# Pretty print first document
zcat shard-00000.jsonl.gz | head -1 | python -m json.tool
```

### View Compressed Files (Windows PowerShell)

```powershell
# Using Python to decompress and view
python -c "import gzip; print(gzip.open('shard-00000.jsonl.gz', 'rt').readline())"

# Count lines in a shard
python -c "import gzip; print(sum(1 for _ in gzip.open('shard-00000.jsonl.gz', 'rt')))"
```

### Calculate Total Size

```powershell
# Get compressed size
(Get-ChildItem -Recurse ./output\*.jsonl.gz | Measure-Object -Property Length -Sum).Sum / 1GB

# Count total shards
(Get-ChildItem -Recurse ./output\*.jsonl.gz).Count
```

### Sample Random Documents

```python
import gzip
import json
import random
from pathlib import Path

def sample_documents(base_dir, n=10):
    """Sample n random documents from the dataset."""
    # Collect all shard files
    shards = list(Path(base_dir).rglob('shard-*.jsonl.gz'))
    
    samples = []
    for _ in range(n):
        # Pick random shard
        shard = random.choice(shards)
        
        # Count lines and pick random line
        with gzip.open(shard, 'rt') as f:
            lines = f.readlines()
            if lines:
                line = random.choice(lines)
                doc = json.loads(line)
                samples.append({
                    'shard': str(shard),
                    'text': doc['text'][:500]  # First 500 chars
                })
    
    return samples

# Example
for sample in sample_documents(r'./output', n=5):
    print(f"\n=== From: {sample['shard']} ===")
    print(sample['text'])
```

---

## Manifest File

The `manifest.json` file contains metadata about the build:

```json
{
  "version": "1.0.0",
  "build_date": "2026-01-15T22:44:00",
  "config_file": "config.example.yaml",
  "total_bytes_written": 10000000000000,
  "total_rows_written": 500000000,
  "datasets": [
    {
      "name": "HuggingFaceFW/fineweb-edu",
      "category": "language",
      "bytes_written": 2000000000000,
      "rows_written": 100000000,
      "shards": 400,
      "duplicates_removed": 5000000
    }
  ],
  "categories": {
    "language": {
      "bytes": 7000000000000,
      "rows": 350000000,
      "percentage": 70.0
    },
    "code": {
      "bytes": 3000000000000,
      "rows": 150000000,
      "percentage": 30.0
    }
  }
}
```

### Reading the Manifest

```python
import json

with open(r'./output\manifest.json', 'r') as f:
    manifest = json.load(f)

print(f"Build date: {manifest['build_date']}")
print(f"Total data: {manifest['total_bytes_written'] / 1e12:.2f} TB")
print(f"Total rows: {manifest['total_rows_written']:,}")

print("\nDatasets:")
for ds in manifest['datasets']:
    print(f"  {ds['name']}: {ds['bytes_written']/1e9:.1f} GB, {ds['rows_written']:,} rows")
```

---

## Checksum Verification

The `checksums.sha256` file contains SHA256 hashes for all shard files:

```
a1b2c3d4e5f6...  language/HuggingFaceFW_fineweb-edu/shard-00000.jsonl.gz
b2c3d4e5f6a1...  language/HuggingFaceFW_fineweb-edu/shard-00001.jsonl.gz
```

### Verify Checksums (Linux/WSL)

```bash
cd ./output
sha256sum -c checksums.sha256
```

### Verify Checksums (Windows PowerShell)

```powershell
# Verify a single file
$hash = (Get-FileHash -Algorithm SHA256 "shard-00000.jsonl.gz").Hash.ToLower()
# Compare with expected hash from checksums.sha256
```

### Verify with Python

```python
import hashlib
from pathlib import Path

def verify_checksums(base_dir):
    """Verify all checksums in the dataset."""
    checksum_file = Path(base_dir) / 'checksums.sha256'
    
    with open(checksum_file, 'r') as f:
        for line in f:
            expected_hash, filepath = line.strip().split('  ')
            full_path = Path(base_dir) / filepath
            
            # Calculate actual hash
            sha256 = hashlib.sha256()
            with open(full_path, 'rb') as file:
                for chunk in iter(lambda: file.read(8192), b''):
                    sha256.update(chunk)
            actual_hash = sha256.hexdigest()
            
            if actual_hash == expected_hash:
                print(f"✓ {filepath}")
            else:
                print(f"✗ {filepath} - MISMATCH!")
                
verify_checksums(r'./output')
```

---

## Integration with Training Frameworks

### PyTorch DataLoader

```python
import gzip
import json
import torch
from torch.utils.data import IterableDataset, DataLoader
from pathlib import Path

class DatasetForgeDataset(IterableDataset):
    """PyTorch IterableDataset for DatasetForge output."""
    
    def __init__(self, base_dir, category=None, tokenizer=None, max_length=512):
        self.base_dir = Path(base_dir)
        self.category = category
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Collect all shard files
        if category:
            self.shards = list((self.base_dir / category).rglob('shard-*.jsonl.gz'))
        else:
            self.shards = list(self.base_dir.rglob('shard-*.jsonl.gz'))
        self.shards.sort()
    
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        
        if worker_info is None:
            # Single worker - process all shards
            shards_to_process = self.shards
        else:
            # Multiple workers - split shards
            per_worker = len(self.shards) // worker_info.num_workers
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = start + per_worker if worker_id < worker_info.num_workers - 1 else len(self.shards)
            shards_to_process = self.shards[start:end]
        
        for shard_file in shards_to_process:
            with gzip.open(shard_file, 'rt', encoding='utf-8') as f:
                for line in f:
                    doc = json.loads(line)
                    text = doc['text']
                    
                    if self.tokenizer:
                        # Tokenize
                        encoded = self.tokenizer(
                            text,
                            truncation=True,
                            max_length=self.max_length,
                            padding='max_length',
                            return_tensors='pt'
                        )
                        yield {
                            'input_ids': encoded['input_ids'].squeeze(),
                            'attention_mask': encoded['attention_mask'].squeeze()
                        }
                    else:
                        yield {'text': text}

# Example usage
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

dataset = DatasetForgeDataset(
    r'./output',
    category='code',
    tokenizer=tokenizer,
    max_length=512
)

dataloader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=4
)

for batch in dataloader:
    print(f"Batch shape: {batch['input_ids'].shape}")
    break
```

### HuggingFace Trainer

```python
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
import gzip
import json
from pathlib import Path

def load_datasetforge_for_training(base_dir, tokenizer, max_samples=None):
    """Load DatasetForge data for HuggingFace Trainer."""
    
    def generate():
        count = 0
        for shard in sorted(Path(base_dir).rglob('shard-*.jsonl.gz')):
            with gzip.open(shard, 'rt') as f:
                for line in f:
                    if max_samples and count >= max_samples:
                        return
                    doc = json.loads(line)
                    yield {'text': doc['text']}
                    count += 1
    
    dataset = Dataset.from_generator(generate)
    
    def tokenize(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=512,
            padding='max_length'
        )
    
    tokenized = dataset.map(tokenize, batched=True, remove_columns=['text'])
    return tokenized

# Example usage
tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

train_dataset = load_datasetforge_for_training(
    r'./output',
    tokenizer,
    max_samples=100000  # Limit for testing
)

model = AutoModelForCausalLM.from_pretrained('gpt2')

training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=1,
    per_device_train_batch_size=8,
    save_steps=1000,
    logging_steps=100,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
)

trainer.train()
```

### DeepSpeed Integration

```python
import deepspeed
import torch
from torch.utils.data import DataLoader

# Use the DatasetForgeDataset from PyTorch example above
dataset = DatasetForgeDataset(r'./output', tokenizer=tokenizer)

# DeepSpeed configuration
ds_config = {
    "train_batch_size": 256,
    "gradient_accumulation_steps": 8,
    "optimizer": {
        "type": "AdamW",
        "params": {
            "lr": 1e-4
        }
    },
    "fp16": {
        "enabled": True
    },
    "zero_optimization": {
        "stage": 2
    }
}

model_engine, optimizer, dataloader, _ = deepspeed.initialize(
    model=model,
    config=ds_config,
    training_data=dataset
)

for batch in dataloader:
    loss = model_engine(batch['input_ids'], labels=batch['input_ids']).loss
    model_engine.backward(loss)
    model_engine.step()
```

---

## Performance Optimization

### Parallel Shard Loading

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path

def load_shard_fast(shard_path):
    """Load a single shard."""
    documents = []
    with gzip.open(shard_path, 'rt', encoding='utf-8') as f:
        for line in f:
            documents.append(json.loads(line)['text'])
    return documents

def load_dataset_parallel(dataset_dir, max_workers=8):
    """Load dataset using multiple threads."""
    shards = sorted(Path(dataset_dir).glob('shard-*.jsonl.gz'))
    all_documents = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(load_shard_fast, shard): shard for shard in shards}
        
        for future in as_completed(futures):
            shard = futures[future]
            try:
                documents = future.result()
                all_documents.extend(documents)
                print(f"Loaded {shard.name}: {len(documents)} documents")
            except Exception as e:
                print(f"Error loading {shard}: {e}")
    
    return all_documents

# Example
documents = load_dataset_parallel(
    r'./output\code\bigcode_starcoderdata_python',
    max_workers=8
)
```

### Memory-Mapped Reading

For very large files, use memory mapping:

```python
import gzip
import json

def stream_with_buffer(shard_path, buffer_size=1024*1024):
    """Stream with larger buffer for better I/O performance."""
    with gzip.open(shard_path, 'rt', encoding='utf-8') as f:
        while True:
            lines = f.readlines(buffer_size)
            if not lines:
                break
            for line in lines:
                yield json.loads(line)
```

### Prefetching for Training

```python
from torch.utils.data import DataLoader

# Install: pip install prefetch_generator
from prefetch_generator import BackgroundGenerator

class DataLoaderX(DataLoader):
    """DataLoader with prefetching."""
    def __iter__(self):
        return BackgroundGenerator(super().__iter__())

# Usage
dataloader = DataLoaderX(dataset, batch_size=32, num_workers=4)
```

---

## Common Use Cases

### Creating a Subset for Experiments

```python
import gzip
import json
import random
from pathlib import Path

def create_subset(base_dir, output_dir, percentage=1.0, seed=42):
    """Create a smaller subset of the dataset for experimentation."""
    random.seed(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for category in ['language', 'code']:
        cat_path = Path(base_dir) / category
        out_cat_path = output_path / category
        out_cat_path.mkdir(exist_ok=True)
        
        for dataset_dir in cat_path.iterdir():
            if not dataset_dir.is_dir():
                continue
            
            out_dataset_path = out_cat_path / dataset_dir.name
            out_dataset_path.mkdir(exist_ok=True)
            
            # Sample documents
            shard_num = 0
            current_shard = []
            
            for shard in sorted(dataset_dir.glob('shard-*.jsonl.gz')):
                with gzip.open(shard, 'rt') as f:
                    for line in f:
                        if random.random() < percentage / 100:
                            current_shard.append(line)
                            
                            # Write shard when full
                            if len(current_shard) >= 10000:
                                out_file = out_dataset_path / f'shard-{shard_num:05d}.jsonl.gz'
                                with gzip.open(out_file, 'wt') as out:
                                    out.writelines(current_shard)
                                print(f"Wrote {out_file}")
                                current_shard = []
                                shard_num += 1
            
            # Write remaining
            if current_shard:
                out_file = out_dataset_path / f'shard-{shard_num:05d}.jsonl.gz'
                with gzip.open(out_file, 'wt') as out:
                    out.writelines(current_shard)

# Create 1% subset
create_subset(r'./output', r'./output-subset-1pct', percentage=1.0)
```

### Combining Language and Code Data

```python
import random
from pathlib import Path

def interleave_datasets(base_dir, language_ratio=0.7):
    """
    Interleave language and code data with specified ratio.
    Yields documents maintaining approximately 70/30 split.
    """
    lang_stream = stream_all_datasets(base_dir, category='language')
    code_stream = stream_all_datasets(base_dir, category='code')
    
    lang_buffer = []
    code_buffer = []
    buffer_size = 1000
    
    while True:
        # Refill buffers
        while len(lang_buffer) < buffer_size:
            try:
                lang_buffer.append(next(lang_stream))
            except StopIteration:
                break
        
        while len(code_buffer) < buffer_size:
            try:
                code_buffer.append(next(code_stream))
            except StopIteration:
                break
        
        if not lang_buffer and not code_buffer:
            break
        
        # Yield based on ratio
        if random.random() < language_ratio and lang_buffer:
            yield lang_buffer.pop(random.randrange(len(lang_buffer)))
        elif code_buffer:
            yield code_buffer.pop(random.randrange(len(code_buffer)))
        elif lang_buffer:
            yield lang_buffer.pop(random.randrange(len(lang_buffer)))

# Example
for i, doc in enumerate(interleave_datasets(r'./output')):
    print(f"[{doc['category']}] {doc['text'][:50]}...")
    if i >= 10:
        break
```

### Evaluating Data Quality

```python
import gzip
import json
from pathlib import Path

def analyze_dataset(dataset_dir, sample_size=10000):
    """Analyze dataset quality metrics."""
    lengths = []
    word_counts = []
    
    count = 0
    for shard in sorted(Path(dataset_dir).glob('shard-*.jsonl.gz')):
        with gzip.open(shard, 'rt') as f:
            for line in f:
                if count >= sample_size:
                    break
                doc = json.loads(line)
                text = doc['text']
                lengths.append(len(text))
                word_counts.append(len(text.split()))
                count += 1
        if count >= sample_size:
            break
    
    print(f"Dataset: {dataset_dir.name}")
    print(f"Sample size: {len(lengths)}")
    print(f"Avg length (chars): {sum(lengths)/len(lengths):.0f}")
    print(f"Avg words: {sum(word_counts)/len(word_counts):.0f}")
    print(f"Min length: {min(lengths)}")
    print(f"Max length: {max(lengths)}")
    print()

# Analyze all datasets
for cat in ['language', 'code']:
    cat_path = Path(r'./output') / cat
    for dataset_dir in sorted(cat_path.iterdir()):
        if dataset_dir.is_dir():
            analyze_dataset(dataset_dir)
```

---

## Quick Reference

### File Locations

| File | Location |
|------|----------|
| Data shards | `./output\{category}\{dataset}\shard-*.jsonl.gz` |
| Manifest | `./output\manifest.json` |
| Checksums | `./output\checksums.sha256` |
| Build log | `./output\datasetforge.log` |
| State file | `./output\.datasetforge_state.json` |

### Data Format

| Property | Value |
|----------|-------|
| Format | JSONL (JSON Lines) |
| Compression | gzip |
| Encoding | UTF-8 |
| Field | `text` (contains document content) |

### Total Sizes

| Category | Size | Percentage |
|----------|------|------------|
| Language | 7,000 GB | 70% |
| Code | 3,000 GB | 30% |
| **Total** | **10,000 GB** | 100% |

### Compressed Size Estimate

With gzip compression (3-5x ratio):
- Uncompressed: 10 TB
- Compressed: ~2-3 TB

---

## Support

For issues with:
- **Loading data**: Check file paths and compression
- **Training integration**: Ensure correct tokenizer settings
- **Performance**: Use parallel loading and streaming
- **Verification**: Run checksum verification

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common issues and solutions.