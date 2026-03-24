# 📄 OCR Document Pipeline

> **Production-grade end-to-end OCR pipeline for extracting structured data from scanned advertisement and email documents.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green)](https://fastapi.tiangolo.com)
[![PaddleOCR](https://img.shields.io/badge/PaddleOCR-2.7-orange)](https://github.com/PaddlePaddle/PaddleOCR)
[![Celery](https://img.shields.io/badge/Celery-5.x-brightgreen)](https://docs.celeryq.dev)
[![Redis](https://img.shields.io/badge/Redis-7-red)](https://redis.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

1. [System Architecture](#system-architecture)
2. [Tech Stack](#tech-stack)
3. [Project Structure](#project-structure)
4. [Pipeline Stages](#pipeline-stages)
5. [NLP Tasks & SLM](#nlp-tasks--slm)
6. [Field Extraction Schema](#field-extraction-schema)
7. [Quick Start](#quick-start)
8. [API Reference](#api-reference)
9. [Configuration](#configuration)
10. [Evaluation](#evaluation)
11. [Insights & Analytics](#insights--analytics)
12. [Challenges & Solutions](#challenges--solutions)
13. [Sample Output](#sample-output)
14. [Running Tests](#running-tests)
15. [Assumptions](#assumptions)
16. [Future Improvements](#future-improvements)

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                                CLIENT LAYER                                                 │
│                                        REST Client / Browser / CLI Script                                   │
└──────────────────────────────────────────────────────┬──────────────────────────────────────────────────────┘
                                                       │  HTTP/REST
┌──────────────────────────────────────────────────────▼──────────────────────────────────────────────────────┐
│                                             FASTAPI APPLICATION                                             │
│                                                                                                             │
│  POST /upload                  POST /process                   POST /batch                   GET /insights  │
│                                                                                                             │
│  ┌──────────┐                       ┌─────────────┐                     ┌──────────────────────────────┐    │
│  │  Upload  │                       │   Process   │                     │     Batch Controller         │    │
│  │  Router  │                       │   Router    │                     │  (sync ≤20 / async Celery)   │    │
│  └────┬─────┘                       └──────┬──────┘                     └──────────────┬───────────────┘    │
└───────┼────────────────────────────────────┼───────────────────────────────────────────┼────────────────────┘
        │                                    │                                           │
        ▼                                    ▼                                           ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                         DOCUMENT PIPELINE (Core)                                            │
│                                                                                                             │
│  ┌──────────────┐                             ┌──────────┐                               ┌──────────────┐   │
│  │ Preprocessor │                             │ OCR      │                               │ Text Cleaner │   │
│  │              │                             │ Factory  │                               │              │   │
│  │ • Grayscale  │                             │          │                               │ • ftfy       │   │
│  │ • Denoise    │            ──▶              │ PaddleOCR│         ──▶                   │ • Unicode    │   │
│  │ • Deskew     │                             │ Tesseract│                               │ • Whitespace │   │
│  │ • Binarise   │                             │ EasyOCR  │                               │ • OCR fixes  │   │
│  │ • Upscale    │                             │          │                               │              │   │
│  └──────────────┘                             └──────────┘                               └──────────────┘   │
│         ▲                                           ▲                                     │                 │
│      Quality                                    Retry +                                   ▼                 │
│      Report                                     Fallback                         ┌────────────────┐         │
│                                                                                  │  Classifier    │         │
│                                                                                  │  (ad / email)  │         │
│                                                                                  └─┬──────────────┘         │
│                                                                                    ▼                        │
│                                                        ┌─────────────────────┬─────┴────────────┐           │
│                                                        ▼                     ▼                  ▼           │
│                                                 ┌──────────────┐     ┌───────────────┐   ┌─────────────┐    │
│                                                 │ Ad Extractor │     │Email Extractor│   │LLM Enhancer │    │
│                                                 │              │     │               │   │ (Optional)  │    │
│                                                 │ • Brand      │     │ • Sender      │   │             │    │
│                                                 │ • Offer      │     │ • Intent      │   │   Bedrock   │    │
│                                                 │ • Discount   │     │ • Sentiment   │   │             │    │
│                                                 │ • CTA        │     │ • Actions     │   │             │    │
│                                                 └──────┬───────┘     └──────┬────────┘   └─────────────┘    │
│                                                        │                    │                               │
│                                                         ────────────────────                                │
│                                                                   │                                         │
│                                                           ┌───────▼──────┐                                  │
│                                                           │  Validator   │                                  │
│                                                           │  + Scorer    │                                  │
│                                                           └───────┬──────┘                                  │
└───────────────────────────────────────────────────────────────────┼─────────────────────────────────────────┘
                                                                    │
                                ┌───────────────────────────────────┼──────────────────────────────────┐
                                ▼                                   ▼                                   ▼
                        ┌────────────────┐                   ┌───────────────┐                   ┌───────────────┐
                        │  JSON Output   │                   │  CSV Output   │                   │   MongoDB /   │
                        │  (per doc +    │                   │  (flat rows)  │                   │  PostgreSQL   │
                        │   batch)       │                   │               │                   │  (optional)   │
                        └────────────────┘                   └───────────────┘                   └───────────────┘
                                                                    │
                                                           ┌────────▼───────┐
                                                           │ Insights Engine│
                                                           │ (analytics +   │
                                                           │  summary rpt)  │
                                                           └────────────────┘
```

### Batch vs. Real-Time Design

| Mode | Trigger | Processing | Scale |
|------|---------|------------|-------|
| **Real-time** | Single `POST /process` | Synchronous, returns result immediately | 1 doc, ~500 ms |
| **Small Batch** | `POST /batch` (`async_mode=false`) | Background task, poll for status | ≤ 20 docs |
| **Large Batch** | `POST /batch` (`async_mode=true`) | Celery workers, Redis queue | 1,000s of docs |
| **Directory** | `POST /batch/directory` | Auto-discover + Celery | Full 6,000-doc corpus |

---

## 🛠 Tech Stack

| Layer | Technology | Reason |
|-------|-----------|--------|
| **OCR (default)** | PaddleOCR 2.7 | Best accuracy on dense/noisy scanned docs; multi-language; lightweight GPU support |
| **OCR (alt)** | Tesseract 5 / EasyOCR | Fallback options — Tesseract for simple layouts; EasyOCR for tilted text |
| **Image Processing** | OpenCV + scikit-image | Battle-tested; Sauvola binarisation outperforms Otsu for uneven illumination |
| **NLP (Core)** | `Qwen/Qwen2.5-0.5B-Instruct` | Small Language Model (SLM) for combined summarisation, sentiment, and NER; CPU-optimised |
| **NLP (Fallback)** | `spaCy en_core_web_sm` | Lightweight NER fallback and keyword-based extraction |
| **Text Repair** | ftfy | Fixes OCR-induced unicode mojibake |
| **Backend** | FastAPI + uvicorn | Async, fast, auto-docs, Pydantic validation |
| **Task Queue** | Celery + Redis | Horizontal scaling for large batch jobs |
| **Storage** | JSON / CSV + optional MongoDB | Structured output; MongoDB for querying at scale |
| **LLM Enhancement** | AWS Bedrock (`amazon.nova-lite-v1:0`) | Optional quality boost for low-confidence documents |
| **Monitoring** | Loguru + Prometheus + Sentry | Production-grade observability |
| **Config** | Pydantic Settings + `.env` | 12-factor app pattern; easy to deploy across environments |

---

## 📁 Project Structure

```
ocr_pipeline/
├── api/                             # FastAPI application layer
│   ├── main.py                      # App factory, middleware, lifespan hooks
│   ├── routes/
│   │   ├── documents.py             # Upload + single-doc processing endpoints
│   │   ├── batch.py                 # Batch + directory processing endpoints
│   │   └── insights.py             # Analytics endpoints
│   └── schemas/
│       └── models.py                # Pydantic request/response models
│
├── config/
│   └── settings.py                  # Centralised config (Pydantic Settings)
│
├── data/
│   └── sample_documents/            # Sample documents for testing
│
├── scripts/
│   └── run_pipeline.py              # CLI batch processor
│
├── src/
│   ├── preprocessing/
│   │   └── image_processor.py       # Denoise, deskew, binarise, upscale
│   │
│   ├── ocr/
│   │   ├── easyocr_engine.py        # EasyOCR adapter
│   │   ├── deepseek_ocr.py          # DeepSeek-OCR (transformers) adapter
│   │   ├── paddle_ocr.py            # PaddleOCR adapter (DEFAULT)
│   │   ├── tesseract_ocr.py         # Tesseract adapter
│   │   └── schemas.py               # OCR result schemas
│   │
│   ├── extraction/
│   │   ├── document_classifier.py   # Ad vs. Email classifier
│   │   ├── advertisement_extractor.py  # Brand, offer, CTA, contact extraction
│   │   ├── email_extractor.py       # Sender, intent, sentiment, actions extraction
│   │   ├── llm_extractor.py         # AWS Bedrock enhancement
│   │   └── nlp_service.py           # Unified SLM-based extraction (Qwen 2.5 0.5B)
│   │
│   ├── validation/
│   │   └── data_validator.py        # Field validation + confidence scoring
│   │
│   ├── pipeline/
│   │   ├── document_pipeline.py     # 9-stage orchestration pipeline
│   │   └── celery_worker.py         # Async batch task definitions
│   │
│   ├── insights/
│   │   └── insights_generator.py    # Analytics + summary report generator
│   │
│   ├── evaluation/
│   │   └── ocr_evaluator.py         # CER, WER, BLEU, field-coverage metrics
│   │
│   └── utils/
│       ├── text_cleaner.py          # Post-OCR text normalisation
│       ├── file_utils.py            # JSON/CSV save, file discovery helpers
│       └── logger.py                # Loguru setup
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_extraction.py
│   └── test_api.py
│
├── outputs/                         # Generated output files (git-ignored)
│   ├── json/
│   ├── csv/
│   └── sample_output.json           # Reference output — committed for review
│
├── .env                             # Environment variables (not committed)
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ⚙️ Pipeline Stages

The core pipeline runs **9 sequential stages**, each with isolated error handling and graceful fallbacks.

**Stage 1 — Image Loading & Normalisation**
Supports PDF, DOCX, TIFF, PNG, and JPG natively. Multi-page PDFs and TIFFs are fully aggregated across all pages to preserve complete document context.

**Stage 2 — Preprocessing** *(OpenCV + scikit-image)*
- Grayscale conversion
- DPI upscaling — images narrower than 1,000 px are bicubic-upscaled
- Gaussian blur + Non-local Means denoising
- Hough-line deskewing (±45°)
- Sauvola adaptive binarisation (fallback: Otsu)
- Morphological border/noise removal
- Quality report (blur score, contrast, noise level, skew angle)

**Stage 3 — OCR Extraction**
Supports PaddleOCR, Tesseract, and EasyOCR as independent, swappable engines. Each engine has its own `tenacity` retry loop with exponential back-off (3 attempts, 1–8 s). If the primary engine's confidence falls below the configured threshold, the pipeline automatically falls back to the next engine.

**Stage 4 — Text Cleaning** *(ftfy + regex)*
- Unicode mojibake repair
- Control character removal
- Hyphenated line-wrap healing
- OCR character-substitution corrections (`0 ↔ O`, `l ↔ I`)
- Whitespace normalisation

**Stage 5 — Document Classification**
Keyword-scoring heuristic using weighted regex patterns. Returns one of `advertisement | email | unknown` along with a confidence score. Both categories are scored simultaneously; the highest score wins.

**Stage 6 — Field Extraction**
Unified extraction via the `NLPService` (Qwen 2.5 0.5B) in a single inference call:
- *Advertisement:* brand, product, tagline, offer, sentiment, summary, named entities
- *Email:* sender, recipient, subject, intent, sentiment, summary, named entities
- *Fallback mode:* regex + spaCy NER + heuristics for high-speed or legacy deployments

**Stage 7 — LLM Enhancement** *(optional)*
Triggered only when `ENABLE_LLM_EXTRACTION=true`. Uses AWS Bedrock (`amazon.nova-lite-v1:0`) to fill missing fields and correct OCR errors in extracted values. Disabled by default to control costs.

**Stage 8 — Validation & Confidence Scoring**
Field-level validation (email regex, phone regex, date formats, etc.) plus a composite confidence score: **70% field coverage + 30% OCR confidence**.

**Stage 9 — Output Serialisation**
- JSON (nested, full detail — one file per document + one batch summary)
- CSV (flattened, analysis-ready)
- Optional: persist to MongoDB or PostgreSQL

---

## NLP Tasks & SLM

The pipeline uses a **Small Language Model (SLM)** to perform all complex NLP tasks in a single inference pass, significantly reducing per-document latency compared to running multiple specialised models.

### Model Details

| Property | Value |
|----------|-------|
| **Architecture** | Qwen 2.5 |
| **Parameter Count** | 0.5 Billion (Instruct-tuned) |
| **Deployment** | CPU-only (torch-ready), minimal memory footprint |
| **Inference Strategy** | Chat-template single-prompt JSON extraction |

### Multi-Task Extraction (Single Call)

Instead of separate inferences for each feature, `NLPService` uses a unified prompt to extract all three outputs at once:

1. **Summarisation** — 3–4 sentence concise summary of the document.
2. **Sentiment Analysis** — Classification into `positive`, `negative`, or `neutral`.
3. **Named Entity Recognition (NER)** — Structured extraction of `PERSON`, `ORG`, `GPE`, and `PRODUCT` entity types.

### Efficiency Gains

| Metric | Before (sequential) | After (unified SLM) |
|--------|---------------------|---------------------|
| Model inferences per doc | 4 | 1 |
| Estimated latency saved | — | ~25–30 seconds |
| Cross-field consistency | ❌ Not guaranteed | ✅ Naturally aligned |

---

## Quick Start

> **Requires Python 3.11.** Earlier versions are not tested.

### Option A — Local Setup

```bash
# 1. Enter the project directory
cd ocr-pipeline

# 2. Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install PyTorch (CPU-only build)
pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.6.0+cpu torchvision==0.21.0+cpu

# 5. Install Tesseract system dependency (Ubuntu / Debian)
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng

# 6. Download the spaCy language model
python -m spacy download en_core_web_sm

# 7. Copy and edit the environment config
cp .env.example .env             # then fill in values as needed

# 8. Start the API server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 9. Open the interactive API docs
open http://localhost:8000/docs
```

### DeepSeek OCR on CPU Hosts (No CUDA)

If your machine has no NVIDIA GPU, use this additional setup:

```bash
# Inside your activated .venv
pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.6.0+cpu
pip install transformers==4.46.3 tokenizers==0.20.3 einops addict easydict
```

> **Note:** `flash-attn` requires CUDA and cannot be built on CPU-only hosts — omit it entirely.

Set these values in `.env`:

```env
OCR_ENGINE=deepseek_ocr
OCR_USE_GPU=false
DEEPSEEK_OCR_MODEL=deepseek-ai/DeepSeek-OCR
DEEPSEEK_OCR_PROMPT=<image>\n<|grounding|>Convert the document to markdown.
DEEPSEEK_OCR_BASE_SIZE=1024
DEEPSEEK_OCR_IMAGE_SIZE=640
DEEPSEEK_OCR_CROP_MODE=true
DEEPSEEK_OCR_TEST_COMPRESS=true
```

### Option B — Docker (Recommended)

```bash
# 1. Create a shared Docker network
docker network create ocr_network

# 2. Start Redis (required for the Celery task queue)
docker run -d \
  --name ocr_redis \
  --network ocr_network \
  -p 6379:6379 \
  redis:7-alpine

# 3. Build the application image
docker build -t targeticon-ocr .

# 4. Start the FastAPI server
docker run -d \
  --name ocr_api \
  --network ocr_network \
  -p 8000:8000 \
  --env-file .env \
  targeticon-ocr

# 5. Start the Celery worker
docker run -d \
  --name ocr_worker \
  --network ocr_network \
  --env-file .env \
  -e CELERY_BROKER_URL=redis://ocr_redis:6379/0 \
  -e CELERY_RESULT_BACKEND=redis://ocr_redis:6379/1 \
  targeticon-ocr \
  celery -A src.pipeline.celery_worker worker --loglevel=info
```

### Option C — CLI Batch Processing

```bash
# Process a directory of TIFF files; output both JSON and CSV with insights
python scripts/run_pipeline.py \
  --input ./data/advertisements \
  --output ./outputs \
  --engine paddleocr \
  --format both \
  --insights \
  --evaluate

# Dry-run with the first 10 files only
python scripts/run_pipeline.py --input ./data --limit 10 --dry-run

# Enable LLM enhancement (requires AWS credentials in .env)
python scripts/run_pipeline.py --input ./data --llm
```

---

## 📡 API Reference

### Upload Document
```http
POST /api/v1/documents/upload
Content-Type: multipart/form-data

Body:
  file: <binary — TIFF / PNG / JPG / PDF / DOCX>
```
```json
// 201 Created
{
  "file_id": "3a7f2c91-b4e1-...",
  "filename": "scan_001.tiff",
  "size_bytes": 2048576,
  "upload_path": "./uploads/3a7f2c91.tiff"
}
```

### Process Document
```http
POST /api/v1/documents/process
Content-Type: application/json

{
  "file_id": "3a7f2c91-b4e1-...",
  "ocr_engine": "paddleocr",
  "enable_llm": false
}
```
```json
// 200 OK — see outputs/sample_output.json for a full example
{ "document_type": "advertisement", "confidence": 0.91, "..." }
```

### Submit Batch
```http
POST /api/v1/batch/process
Content-Type: application/json

{
  "file_ids": ["uuid1", "uuid2"],
  "ocr_engine": "paddleocr",
  "async_mode": true
}
```
```json
// 200 OK
{
  "batch_id": "a1b2c3d4",
  "total": 50,
  "status_url": "/api/v1/batch/a1b2c3d4"
}
```

### Process a Directory (Bulk)
```http
POST /api/v1/batch/directory
Content-Type: application/json

{
  "directory": "/data/ads",
  "max_files": 3000
}
```
```json
// 200 OK
{
  "batch_id": "x9y8z7w6",
  "total": 3000,
  "status_url": "/api/v1/batch/x9y8z7w6"
}
```

### Poll Batch Status
```http
GET /api/v1/batch/{batch_id}
```
```json
// 200 OK
{
  "batch_id": "a1b2c3d4",
  "total": 3000,
  "completed": 1842,
  "pending": 1158,
  "failed": 0,
  "status": "processing"
}
```

### Generate Insights
```http
POST /api/v1/insights/generate
Content-Type: application/json

{
  "batch_id": "a1b2c3d4"
}
```
```json
// 200 OK — see Insights & Analytics section for response structure
{ "document_type_distribution": { "advertisement": 3100, "email": 2743 }, "..." }
```

---

## ⚙️ Configuration

All settings are loaded from `.env` via Pydantic Settings. Copy `.env.example` to `.env` and adjust as needed.

```env
# ── OCR ──────────────────────────────────────────────────────────────
OCR_ENGINE=paddleocr           # paddleocr | tesseract | easyocr | deepseek_ocr
OCR_USE_GPU=false              # Set to true if a CUDA device is available
OCR_CONFIDENCE_THRESHOLD=0.6   # Confidence gate before engine fallback
OCR_LANG=en                    # Language code passed to the OCR engine

# ── DeepSeek OCR (CPU) ────────────────────────────────────────────────
DEEPSEEK_OCR_MODEL=deepseek-ai/DeepSeek-OCR
DEEPSEEK_OCR_BASE_SIZE=1024
DEEPSEEK_OCR_IMAGE_SIZE=640
DEEPSEEK_OCR_CROP_MODE=true
DEEPSEEK_OCR_TEST_COMPRESS=true

# ── LLM Enhancement ───────────────────────────────────────────────────
ENABLE_LLM_EXTRACTION=false    # Set to true to enable AWS Bedrock enhancement
AWS_DEFAULT_REGION=us-east-1
# AWS credentials are resolved via the standard AWS credential chain

# ── Output ────────────────────────────────────────────────────────────
OUTPUT_FORMAT=both             # json | csv | both

# ── Batch Processing ──────────────────────────────────────────────────
BATCH_SIZE=1000
MAX_WORKERS=4

# ── Celery / Redis ────────────────────────────────────────────────────
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/1
```

---

## 📈 Evaluation

### OCR Accuracy (with ground truth)

```python
from src.evaluation.ocr_evaluator import evaluator

metrics = evaluator.evaluate_ocr(
    hypothesis="extracted OCR text",
    reference="ground truth text"
)
# Returns: CER, WER, BLEU-1, BLEU-2, char_accuracy, word_accuracy
```

### Extraction Quality (without ground truth)

```python
intrinsic = evaluator.evaluate_intrinsic(result_dict)
# Returns: field_coverage, confidence_score, quality_tier (HIGH | MEDIUM | LOW)
```

---

## 💡 Insights & Analytics

Once a batch is complete, the Insights Engine aggregates results into a structured analytics report.

### Endpoint

```http
POST /api/v1/insights/generate
{ "batch_id": "<batch_id>" }
```

### Report Contents

| Metric | Description |
|--------|-------------|
| `document_type_distribution` | Count of `advertisement`, `email`, and `unknown` documents |
| `quality_tier_breakdown` | Count of `HIGH`, `MEDIUM`, and `LOW` quality documents |
| `top_brands` | Most frequently appearing brand names across advertisement docs |
| `intent_distribution` | Email intent breakdown (`inquiry`, `complaint`, `promotion`, etc.) |
| `sentiment_distribution` | Aggregate `positive / negative / neutral` across the full corpus |
| `avg_confidence_score` | Mean composite confidence score across all processed documents |
| `low_confidence_docs` | List of document IDs scoring below the configured threshold |
| `ocr_engine_usage` | Breakdown of which OCR engine produced each result (primary vs. fallback) |
| `processing_time_stats` | Min, max, mean, and p95 processing time per document |

The report is available as a JSON response from the API and is also saved to `outputs/insights_<batch_id>.json`.

---

## 🔧 Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| **Noisy / low-quality scans** | Non-local Means denoising + Sauvola binarisation instead of Otsu; quality report flags low-quality images before extraction |
| **Skewed documents** | Hough-line transform detects angle; median of top-50 detected lines for robustness; `warpAffine` correction |
| **OCR character errors** | `ftfy` unicode repair; targeted regex corrections (`0/O`, `l/I`); optional LLM post-correction via Bedrock |
| **Low OCR confidence** | Automatic fallback chain: PaddleOCR → Tesseract → EasyOCR; confidence gate at 0.6 |
| **Transient OCR failures** | `tenacity` retry with exponential back-off (3 attempts, 1–8 s) per engine |
| **Missing extraction fields** | Multi-strategy extraction (regex → NER → heuristics → LLM); graceful degradation at every stage |
| **Mixed document layouts** | Keyword-scoring classifier scores both `ad` and `email` categories simultaneously; picks highest |
| **Processing 6,000 docs** | Celery distributed workers; Redis task queue; `--concurrency=4` on CPU (higher on GPU) |
| **Large multi-page TIFF files** | Streaming read via PIL; all pages aggregated for complete context |
| **Small / low-DPI text** | Auto-upscale to ≥ 1,000 px width using bicubic interpolation before OCR |

---

## 💾 Sample Output

A committed reference output is available at `outputs/sample_output.json`. It includes:

- An **advertisement** document with brand, discount, price, CTA, and contact fields extracted.
- An **email** document with sender, intent, sentiment, urgency, and action items extracted.
- Per-document **quality reports** (blur score, skew angle, contrast) and **confidence scores**.

---

## 🧪 Running Tests

```bash
# Run the full test suite
pytest

# Unit tests only (fast, no I/O)
pytest -m unit

# With HTML coverage report
pytest --cov=src --cov=api --cov-report=html

# Run a specific module
pytest tests/test_extraction.py -v
```

---
