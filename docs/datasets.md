# DatasetForge Dataset Reference

This document provides complete documentation for all 22 validated datasets used in the DatasetForge production configuration.

**Last Validated:** 2026-01-15  
**Validation Result:** 22/22 PASSED  
**Total Size:** 10,000 GB (10 TB)

---

## Table of Contents

1. [Language Datasets (7,000 GB - 70%)](#language-datasets-7000-gb---70)
2. [Code Datasets (3,000 GB - 30%)](#code-datasets-3000-gb---30)
3. [Dataset Quick Reference](#dataset-quick-reference)
4. [Text Column Reference](#text-column-reference)

---

## Language Datasets (7,000 GB - 70%)

### 1. HuggingFaceFW/fineweb-edu

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |
| **Format** | Parquet |
| **Text Column** | `text` |
| **Requested Size** | 2,000 GB |
| **Available Size** | 7,252.7 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED |

**Description:**  
Filtered and deduplicated web content with educational focus. High quality baseline for general knowledge. Contains web pages that have been scored for educational value.

**Columns:**
- `text` - Main text content
- `url` - Source URL
- `score` - Educational quality score
- Additional metadata columns

**Quirks:** None - this is one of the most reliable datasets.

---

### 2. HuggingFaceFW/fineweb

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/HuggingFaceFW/fineweb |
| **Format** | Parquet |
| **Text Column** | `text` |
| **Requested Size** | 4,825 GB |
| **Available Size** | 87,755.2 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED |

**Description:**  
Large-scale filtered web content. The primary web crawl dataset, containing massive amounts of general web text. This dataset absorbs slack from other removed/reduced datasets.

**Columns:**
- `text` - Main text content
- `url` - Source URL
- Additional metadata columns

**Quirks:** None - extremely large dataset with plenty of headroom.

---

### 3. wikimedia/wikipedia:20231101.en

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/wikimedia/wikipedia |
| **Format** | Parquet |
| **Subset** | `20231101.en` |
| **Text Column** | `text` |
| **Requested Size** | 18 GB |
| **Available Size** | 18.81 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED (with warning) |

**Description:**  
English Wikipedia articles in Parquet format. Provides encyclopedic knowledge for factual grounding.

**Columns:**
- `id` - Article ID
- `url` - Wikipedia URL
- `title` - Article title
- `text` - Article content

**Quirks:**
- ⚠️ Available data (18.81 GB) is close to requested size (18.00 GB)
- **IMPORTANT:** Do NOT use the old `wikipedia` dataset - it uses Python loading scripts which are not supported in datasets library 4.x. Always use `wikimedia/wikipedia` instead.

**Config Example:**
```yaml
- name: wikimedia/wikipedia
  subset: "20231101.en"
  split: train
  size_gb: 18
  text_column: text
  category: language
```

---

### 4. wikimedia/wikipedia:20231101.de

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/wikimedia/wikipedia |
| **Format** | Parquet |
| **Subset** | `20231101.de` |
| **Text Column** | `text` |
| **Requested Size** | 8 GB |
| **Available Size** | 8.96 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED |

**Description:**  
German Wikipedia articles for multilingual coverage.

**Columns:** Same as English Wikipedia.

**Quirks:** Same as English Wikipedia - use `wikimedia/wikipedia`, not `wikipedia`.

---

### 5. wikimedia/wikipedia:20231101.fr

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/wikimedia/wikipedia |
| **Format** | Parquet |
| **Subset** | `20231101.fr` |
| **Text Column** | `text` |
| **Requested Size** | 7 GB |
| **Available Size** | 7.51 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED (with warning) |

**Description:**  
French Wikipedia articles for multilingual coverage.

**Columns:** Same as English Wikipedia.

**Quirks:**
- ⚠️ Available data (7.51 GB) is close to requested size (7.00 GB)
- Same as English Wikipedia - use `wikimedia/wikipedia`, not `wikipedia`.

---

### 6. Skylion007/openwebtext

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/Skylion007/openwebtext |
| **Format** | Parquet |
| **Text Column** | `text` |
| **Requested Size** | 35 GB |
| **Available Size** | 37.04 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED (with warning) |

**Description:**  
High-quality web content linked from Reddit. Provides conversational and discussion-style text.

**Columns:**
- `text` - Main text content

**Quirks:**
- ⚠️ Available data (37.04 GB) is close to requested size (35.00 GB)
- **IMPORTANT:** Do NOT use `openwebtext2` - it may use Python loading scripts. Use `Skylion007/openwebtext` instead.

---

### 7. HuggingFaceH4/stack-exchange-preferences

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences |
| **Format** | Parquet |
| **Text Column** | `question` |
| **Requested Size** | 50 GB |
| **Available Size** | 53.62 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED (with warning) |

**Description:**  
Question-answer pairs from StackExchange for explanation patterns and Q&A format training.

**Columns:**
- `question` - The question text (used as text column)
- `answers` - Answer responses
- Additional metadata

**Quirks:**
- ⚠️ Available data (53.62 GB) is close to requested size (50.00 GB)
- Text column is `question`, not `text`

**Config Example:**
```yaml
- name: HuggingFaceH4/stack-exchange-preferences
  split: train
  size_gb: 50
  text_column: question  # Note: not 'text'
  category: language
```

---

### 8. ccdv/arxiv-summarization

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/ccdv/arxiv-summarization |
| **Format** | Parquet |
| **Text Column** | `article` |
| **Requested Size** | 7 GB |
| **Available Size** | 7.11 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED (with warning) |

**Description:**  
arXiv papers with summaries for math, CS, and physics. Supports logical reasoning and scientific understanding.

**Columns:**
- `article` - Full article text (used as text column)
- `abstract` - Article abstract/summary

**Quirks:**
- ⚠️ Available data (7.11 GB) is close to requested size (7.00 GB)
- Text column is `article`, not `text`
- Originally requested 200 GB but only 7.11 GB available

**Config Example:**
```yaml
- name: ccdv/arxiv-summarization
  split: train
  size_gb: 7
  text_column: article  # Note: not 'text'
  category: language
```

---

### 9. open-web-math/open-web-math

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/open-web-math/open-web-math |
| **Format** | Parquet |
| **Text Column** | `text` |
| **Requested Size** | 50 GB |
| **Available Size** | 52.76 GB |
| **Category** | language |
| **Auth Required** | No |
| **Validated** | ✅ PASSED (with warning) |

**Description:**  
Mathematical content from the web for math reasoning. Supports coding and logical applications by providing mathematical context.

**Columns:**
- `text` - Mathematical content

**Quirks:**
- ⚠️ Available data (52.76 GB) is close to requested size (50.00 GB)
- Originally requested 400 GB but only 52.76 GB available

---

## Code Datasets (3,000 GB - 30%)

All code datasets use `bigcode/starcoderdata` with the `data_dir` parameter to select specific programming languages.

### Important Notes for StarCoderData

| Property | Value |
|----------|-------|
| **HuggingFace URL** | https://huggingface.co/datasets/bigcode/starcoderdata |
| **Format** | Parquet |
| **Text Column** | `content` |
| **Auth Required** | Yes - must accept license |
| **Selection Method** | `data_dir` parameter |

**Columns:**
- `id` - Unique identifier
- `content` - **Source code content** (this is the text column)
- `max_stars_repo_path` - Path in the repository
- `max_stars_repo_name` - Repository name
- `max_stars_count` - Star count

**Critical Information:**
- **DO NOT** use `bigcode/the-stack-v2` - it is METADATA ONLY and does not contain actual source code
- **MUST** use `data_dir` parameter to select languages, NOT a filter
- **MUST** accept the license at HuggingFace before use

**Authentication Setup:**
1. Create account at https://huggingface.co
2. Visit https://huggingface.co/datasets/bigcode/starcoderdata
3. Accept the license agreement
4. Create access token at https://huggingface.co/settings/tokens
5. Add to `.env` file: `HF_TOKEN=hf_your_token_here`

---

### 10. bigcode/starcoderdata:python

| Property | Value |
|----------|-------|
| **data_dir** | `python` |
| **Requested Size** | 750 GB |
| **Validated** | ✅ PASSED |

**Description:** Python source code. Primary programming language for ML/data science.

**Config Example:**
```yaml
- name: bigcode/starcoderdata
  data_dir: python
  split: train
  size_gb: 750
  text_column: content
  category: code
```

---

### 11. bigcode/starcoderdata:javascript

| Property | Value |
|----------|-------|
| **data_dir** | `javascript` |
| **Requested Size** | 400 GB |
| **Validated** | ✅ PASSED |

**Description:** JavaScript source code. Dominant web language for frontend and Node.js.

---

### 12. bigcode/starcoderdata:typescript

| Property | Value |
|----------|-------|
| **data_dir** | `typescript` |
| **Requested Size** | 200 GB |
| **Validated** | ✅ PASSED |

**Description:** TypeScript source code. Growing adoption in enterprise web development.

---

### 13. bigcode/starcoderdata:java

| Property | Value |
|----------|-------|
| **data_dir** | `java` |
| **Requested Size** | 360 GB |
| **Validated** | ✅ PASSED |

**Description:** Java source code. Enterprise and Android development.

---

### 14. bigcode/starcoderdata:c

| Property | Value |
|----------|-------|
| **data_dir** | `c` |
| **Requested Size** | 180 GB |
| **Validated** | ✅ PASSED |

**Description:** C source code. Low-level systems and embedded development.

---

### 15. bigcode/starcoderdata:cpp

| Property | Value |
|----------|-------|
| **data_dir** | `cpp` |
| **Requested Size** | 180 GB |
| **Validated** | ✅ PASSED |

**Description:** C++ source code. Game engines and performance-critical applications.

---

### 16. bigcode/starcoderdata:go

| Property | Value |
|----------|-------|
| **data_dir** | `go` |
| **Requested Size** | 240 GB |
| **Validated** | ✅ PASSED |

**Description:** Go source code. Kubernetes, Docker, and cloud infrastructure tooling.

---

### 17. bigcode/starcoderdata:rust

| Property | Value |
|----------|-------|
| **data_dir** | `rust` |
| **Requested Size** | 240 GB |
| **Validated** | ✅ PASSED |

**Description:** Rust source code. Modern systems language with safety focus.

---

### 18. bigcode/starcoderdata:c-sharp

| Property | Value |
|----------|-------|
| **data_dir** | `c-sharp` |
| **Requested Size** | 150 GB |
| **Validated** | ✅ PASSED |

**Description:** C# source code. .NET ecosystem and Unity game development.

**Note:** The data_dir is `c-sharp`, not `csharp` or `c#`.

---

### 19. bigcode/starcoderdata:php

| Property | Value |
|----------|-------|
| **data_dir** | `php` |
| **Requested Size** | 90 GB |
| **Validated** | ✅ PASSED |

**Description:** PHP source code. WordPress and legacy web applications.

---

### 20. bigcode/starcoderdata:ruby

| Property | Value |
|----------|-------|
| **data_dir** | `ruby` |
| **Requested Size** | 90 GB |
| **Validated** | ✅ PASSED |

**Description:** Ruby source code. Ruby on Rails web framework.

---

### 21. bigcode/starcoderdata:shell

| Property | Value |
|----------|-------|
| **data_dir** | `shell` |
| **Requested Size** | 60 GB |
| **Validated** | ✅ PASSED |

**Description:** Shell scripts. Bash, CI/CD pipelines, DevOps automation.

---

### 22. bigcode/starcoderdata:sql

| Property | Value |
|----------|-------|
| **data_dir** | `sql` |
| **Requested Size** | 60 GB |
| **Validated** | ✅ PASSED |

**Description:** SQL scripts. Database queries and schemas.

---

## Dataset Quick Reference

| # | Dataset | Size | Text Column | Category |
|---|---------|------|-------------|----------|
| 1 | HuggingFaceFW/fineweb-edu | 2,000 GB | text | language |
| 2 | HuggingFaceFW/fineweb | 4,825 GB | text | language |
| 3 | wikimedia/wikipedia:20231101.en | 18 GB | text | language |
| 4 | wikimedia/wikipedia:20231101.de | 8 GB | text | language |
| 5 | wikimedia/wikipedia:20231101.fr | 7 GB | text | language |
| 6 | Skylion007/openwebtext | 35 GB | text | language |
| 7 | HuggingFaceH4/stack-exchange-preferences | 50 GB | question | language |
| 8 | ccdv/arxiv-summarization | 7 GB | article | language |
| 9 | open-web-math/open-web-math | 50 GB | text | language |
| 10 | bigcode/starcoderdata:python | 750 GB | content | code |
| 11 | bigcode/starcoderdata:javascript | 400 GB | content | code |
| 12 | bigcode/starcoderdata:typescript | 200 GB | content | code |
| 13 | bigcode/starcoderdata:java | 360 GB | content | code |
| 14 | bigcode/starcoderdata:c | 180 GB | content | code |
| 15 | bigcode/starcoderdata:cpp | 180 GB | content | code |
| 16 | bigcode/starcoderdata:go | 240 GB | content | code |
| 17 | bigcode/starcoderdata:rust | 240 GB | content | code |
| 18 | bigcode/starcoderdata:c-sharp | 150 GB | content | code |
| 19 | bigcode/starcoderdata:php | 90 GB | content | code |
| 20 | bigcode/starcoderdata:ruby | 90 GB | content | code |
| 21 | bigcode/starcoderdata:shell | 60 GB | content | code |
| 22 | bigcode/starcoderdata:sql | 60 GB | content | code |

---

## Text Column Reference

Not all datasets use `text` as the text column. Here's a quick reference:

| Text Column | Datasets |
|-------------|----------|
| `text` | fineweb-edu, fineweb, wikipedia (all), openwebtext, open-web-math |
| `question` | stack-exchange-preferences |
| `article` | arxiv-summarization |
| `content` | starcoderdata (all languages) |

---

## Available Languages in StarCoderData

The `bigcode/starcoderdata` dataset supports 86 programming languages via the `data_dir` parameter:

**Currently Used (13):**
python, javascript, typescript, java, c, cpp, go, rust, c-sharp, php, ruby, shell, sql

**Additional Available:**
swift, kotlin, scala, r, julia, lua, perl, haskell, ocaml, elixir, clojure, erlang, powershell, html, css, markdown, json, yaml, xml, and many more

To add a new language, use:
```yaml
- name: bigcode/starcoderdata
  data_dir: <language-name>
  split: train
  size_gb: <desired-size>
  text_column: content
  category: code
```