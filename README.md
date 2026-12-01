# RAG Document Ingestion Pipeline

A modular Python-based document ingestion pipeline for preparing unstructured documents for Retrieval-Augmented Generation (RAG) applications.

## Overview

This project implements the document ingestion lifecycle, from discovering and validating files to generating embeddings and storing document chunks in ChromaDB.

It focuses on reliable document processing, duplicate detection, metadata management, incremental updates, testing, and performance optimization.

**Current scope:** Document ingestion only. Retrieval, reranking, and LLM-based answer generation are not included.

## Architecture

```text
                    Input Documents
                           |
                           v
                    File Discovery
                           |
                           v
                  File Validation
                           |
                           v
                   Document Parsing
                           |
                           v
                  Text Cleaning
                           |
                           v
                    Deduplication
                           |
                           v
                       Chunking
                           |
                           v
                 Metadata Management
                           |
                           v
                 Embedding Generation
                           |
                           v
                 ChromaDB Vector Store
                           |
                           v
             Incremental Updates & Recovery
```

## Features

### 1. File Discovery
- Recursive document discovery.
- Optimized directory scanning using `os.scandir()`.
- Performance comparison between discovery implementations.

### 2. File Validation
- Supports PDF, DOCX, TXT, HTML, and Markdown files.
- Checks file existence, extension, readability, and empty files.
- Performs basic PDF signature validation.

### 3. Document Parsing
- Extracts text from supported document formats.
- Supports PDF pages, DOCX paragraphs and tables, HTML, and Markdown.

### 4. Text Cleaning
- Removes unwanted control characters.
- Unicode normalization using NFC.
- Whitespace normalization.
- Empty-content validation.

### 5. Deduplication
- SHA-256 content hashing.
- Exact duplicate detection.
- Batch and generator-based processing.

### 6. Chunking
- Fixed-size word-based chunking.
- Configurable chunk overlap.
- Token-based chunking using a pretrained GPT-2 tokenizer.
- Generator-based chunking.

### 7. Metadata Management
- Unique document identifiers.
- Document-level metadata.
- Chunk-level metadata.
- Document-to-chunk relationships.

### 8. Embedding Generation
- Uses `sentence-transformers/all-MiniLM-L6-v2`.
- Generates 384-dimensional embeddings.
- Supports single-text and batch embedding generation.
- Validates embedding dimensions and numerical values.

### 9. Vector Storage
- ChromaDB persistent vector storage.
- Cosine similarity configuration.
- Chunk upsert operations.
- Replacement of outdated document chunks.

### 10. Incremental Ingestion
- Detects new, unchanged, and modified documents.
- Maintains a persistent document registry.
- Skips unchanged documents.
- Replaces outdated chunks for modified documents.
- Includes recovery handling for interrupted operations.
- Supports incremental document deletion.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.10 |
| Document Processing | pypdf, python-docx, BeautifulSoup, Markdown |
| Machine Learning | PyTorch |
| NLP / Tokenization | Hugging Face Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Data Processing | NumPy |
| Testing | Pytest |
| Profiling | cProfile, memory profiling |
| Version Control | Git, GitHub |

## Project Structure

```text
RAG/
│
├── benchmarking/
│
├── config/
│
├── data/
│   └── raw/
│
├── src/
│   ├── ingestion/
│   │   ├── file_discovery.py
│   │   ├── file_validator.py
│   │   ├── document_parser.py
│   │   ├── change_detector.py
│   │   ├── document_registry.py
│   │   └── incremental_ingestion.py
│   │
│   ├── cleaning/
│   │   └── text_cleaner.py
│   │
│   ├── deduplication/
│   │   └── document_deduplicator.py
│   │
│   ├── chunking/
│   │   └── text_chunker.py
│   │
│   ├── metadata/
│   │   └── metadata_manager.py
│   │
│   ├── embeddings/
│   │   └── embedding_generator.py
│   │
│   └── vector_store/
│       └── chroma_store.py
│
├── tests/
│   ├── unit_testing/
│   └── integration_testing/
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites
- Python 3.10
- Git
- Internet connection for downloading dependencies and the embedding model.

### 1. Clone the repository

```bash
git clone https://github.com/somi4085/rag-document-ingestion.git
cd rag-document-ingestion
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Testing

Run the test suite from the project root:

```bash
python -m pytest
```

Run tests with verbose output:

```bash
python -m pytest -v
```

## Performance Evaluation

The project includes benchmarking and profiling for:

- File discovery latency and throughput.
- Parsing and text-cleaning performance.
- Deduplication throughput.
- Chunking latency and memory usage.
- Embedding batch-size comparisons.
- ChromaDB insertion throughput.
- Incremental ingestion latency for new, unchanged, and modified documents.

Profiling tools include `cProfile`, execution-time measurements, and memory profiling.

## Engineering Considerations

- SHA-256 detects exact content duplicates; it does not identify semantic duplicates.
- The current JSON document registry is intended for a simple local, single-process workflow. Concurrent writers require a stronger storage mechanism.
- Scanned PDF OCR is not currently implemented.
- Renaming a file is treated as a new document because the registry identifies documents using normalized file paths.
- Whitespace normalization may need format-specific handling for code or documents where spacing is significant.

## Deployment Roadmap

Planned deployment improvements:

- FastAPI endpoints for document ingestion and management.
- Environment-based configuration for persistent data paths.
- Docker containerization.
- Persistent volume management for ChromaDB and registry data.
- Monitoring and operational reliability.
- Cloud deployment.

## Project Goal

To demonstrate practical AI engineering skills in document processing, embedding generation, vector database integration, incremental data pipelines, automated testing, performance profiling, and deployment preparation.