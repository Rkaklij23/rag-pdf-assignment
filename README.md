# PDF RAG Assignment

A simple Retrieval-Augmented Generation (RAG) app that answers questions from PDF documents with accurate citations (document name, page number, and retrieved text snippet).

## Architecture

```
PDFs → PyMuPDF parser → text chunks (with page metadata)
     → sentence-transformers embeddings → Qdrant vector store
User question → semantic search (top-k chunks) → OpenRouter LLM → answer + citations
```

**Components:** PDF ingestion and chunking, local embedding generation, Qdrant for vector search, OpenRouter (free model) for answer generation. If no relevant context is found, the app responds that the information is not in the supplied documents.

## Libraries

| Library | Purpose |
|---------|---------|
| PyMuPDF (`pymupdf`) | PDF text extraction with page numbers |
| sentence-transformers | Local embedding generation |
| qdrant-client | Vector storage and similarity search |
| openai | OpenRouter API (OpenAI-compatible) |
| python-dotenv | Environment configuration |
| rich | CLI output formatting |

## Embedding Model

**`sentence-transformers/all-MiniLM-L6-v2`** — 384-dimensional embeddings, runs locally (no API cost), good balance of speed and retrieval quality.

## Assumptions

- PDFs are text-based (not scanned images); OCR is not included.
- OpenRouter API key is required; only free models are used (`openai/gpt-oss-20b:free` by default).
- Qdrant runs locally via Docker on port 6333.
- Assignment PDFs are downloaded manually into `data/pdfs/`.
- Chunks are ~800 characters with 120-character overlap, scoped to a single page for accurate page citations.

## How to Run

### 1. Prerequisites

- Python 3.11+
- Docker (for Qdrant)
- [OpenRouter](https://openrouter.ai/) API key (free tier)

### 2. Download PDFs

Download the assignment PDFs from [Google Drive](https://drive.google.com/drive/folders/1VN7E4YfANr4Zde4sias_JZw6piyLHvu2?usp=sharing) and place them in `data/pdfs/`.

### 3. Setup

```bash
cd rag-pdf-assignment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Windows — use cp on macOS/Linux
# Edit .env and set OPENROUTER_API_KEY
```

### 4. Start Qdrant

```bash
docker compose up -d
```

### 5. Ingest PDFs

```bash
python -m src.main ingest
```

### 6. Ask Questions

Single question:

```bash
python -m src.main ask "What is the leave policy?"
```

Interactive mode:

```bash
python -m src.main chat
```

Each answer includes document name, page number, and the retrieved text snippet used.

## Demo Video Checklist

1. Run ingest, then ask 3+ questions from the PDFs (show answers and citations).
2. Ask one question not in the PDFs — verify the "not available" response.
