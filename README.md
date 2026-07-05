# RAG Support Agent

A document Q&A assistant built on a Retrieval-Augmented Generation (RAG) pipeline. Upload PDF, DOCX, or TXT files, then ask questions in natural language — the system retrieves the most relevant passages using **hybrid search + reranking** and generates grounded, source-cited answers with a Mistral LLM.

## Features

- **Document ingestion** — upload PDF / DOCX / TXT, with text cleaning, chunking, and embedding.
- **Hybrid retrieval** — dense vector search (Qdrant) + BM25 keyword search, merged with Reciprocal Rank Fusion.
- **Cross-encoder reranking** — a second-stage reranker scores `(query, chunk)` pairs for higher precision.
- **Grounded generation** — answers are constrained to retrieved context, with an "I don't know" fallback and a confidence threshold to guard against hallucination.
- **Feedback loop** — thumbs up/down ratings per answer, persisted for later evaluation.
- **React frontend** — chat UI with document sidebar, source citations, confidence display, and suggestions.

## Architecture

```
                ┌──────────────┐
  PDF/DOCX/TXT  │   Frontend   │  React + Vite (chat UI, upload, feedback)
      │         └──────┬───────┘
      │                │ HTTP (axios)
      ▼                ▼
┌─────────────────────────────────────────────┐
│                FastAPI backend               │
│                                              │
│  /upload   extract → clean → chunk → embed   │
│  /chat     hybrid search → rerank → LLM      │
│  /feedback store thumbs up/down              │
└───────┬───────────────────┬──────────────────┘
        │                   │
        ▼                   ▼
   ┌─────────┐         ┌──────────┐
   │ Postgres│         │  Qdrant  │
   │ metadata│         │ vectors  │
   └─────────┘         └──────────┘
```

**Retrieval pipeline** (`backend/app/retrieval.py`):

```
query ─┬─ dense search (all-MiniLM-L6-v2 embeddings, Qdrant) ─┐
       └─ BM25 keyword search (full corpus) ─────────────────┘
                          │
                Reciprocal Rank Fusion
                          │
             cross-encoder rerank (ms-marco-MiniLM-L-6-v2)
                          │
              top-k chunks → LLM (mistral-small-latest)
```

## Tech stack

| Layer        | Technology                                                        |
|--------------|-------------------------------------------------------------------|
| Backend      | FastAPI, SQLAlchemy, Uvicorn                                       |
| Embeddings   | sentence-transformers `all-MiniLM-L6-v2` (384-dim)                |
| Reranker     | `cross-encoder/ms-marco-MiniLM-L-6-v2`                            |
| Vector store | Qdrant                                                             |
| Metadata DB  | PostgreSQL                                                         |
| Keyword      | rank-bm25                                                          |
| LLM          | Mistral (`mistral-small-latest`) via LangChain                    |
| Frontend     | React 19, Vite, TypeScript, axios                                 |

## Data model (Postgres)

- **Document** — one row per uploaded file (`filename`, `status`, `chunk_count`).
- **Chunk** — one row per text chunk, linked to its Qdrant vector via `qdrant_point_id`.
- **ChatMessage** — user and assistant messages, with `confidence` and `model_used`.
- **Feedback** — thumbs up/down rating attached to an assistant message.

## Getting started

### Prerequisites

- Python 3.14+
- Node.js (for the frontend)
- Docker (for Postgres + Qdrant)
- A Mistral API key

### 1. Start the infrastructure

```bash
docker compose up -d
```

This launches Postgres (`localhost:5432`) and Qdrant (`localhost:6333`).

### 2. Configure environment

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key
DATABASE_URL=postgresql://raguser:ragpass@localhost:5432/ragdb
QDRANT_URL=http://localhost:6333
```

### 3. Install backend dependencies & run

```bash
# with uv (recommended)
uv sync

# or with pip
pip install -r requirements.txt
```

Create the database tables, then start the API:

```bash
cd backend
python create_tables.py        # or tables auto-create on first startup
uvicorn app.main:app --reload
```

The API runs at `http://localhost:8000` (interactive docs at `/docs`).

### 4. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

The UI runs at `http://localhost:5173` and talks to the backend at `http://localhost:8000`.

## API

### `POST /upload`
Upload a document (`.pdf`, `.docx`, `.txt`, max 10 MB) as multipart form data. Extracts, chunks, embeds, and stores the file.

```json
{ "document_id": 1, "filename": "doc.pdf", "status": "ready", "chunk_count": 12 }
```

### `POST /chat`
Ask a question. Runs the hybrid retrieval pipeline and returns a grounded answer with sources.

```json
// request
{ "query": "How do I reset my password?" }

// response
{
  "message_id": 42,
  "answer": "...",
  "confidence": 3.14,
  "sources": [{ "document_id": 1, "text": "...", "score": 0.987 }]
}
```

### `POST /feedback`
Rate an assistant message (`rating` is `1` for thumbs up, `-1` for thumbs down).

```json
{ "message_id": 42, "rating": 1, "comment": "helpful" }
```

## Project structure

```
rag-support-agent/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI app & endpoints
│   │   ├── ingestion.py     # extract → clean → chunk → embed → store
│   │   ├── retrieval.py     # hybrid search, RRF, rerank, generation
│   │   ├── models.py        # SQLAlchemy models
│   │   └── db.py            # DB engine & session
│   └── create_tables.py
├── frontend/                # React + Vite chat UI
├── scripts/_reference/      # standalone experiments (chunk/embed/qdrant/mistral)
├── docker-compose.yml       # Postgres + Qdrant
├── pyproject.toml
└── requirements.txt
```

## Notes

- `CONFIDENCE_THRESHOLD` in `retrieval.py` is a reranker-score cutoff; below it, the agent returns a fixed "I don't know" rather than calling the LLM. Cross-encoder scores are unbounded logits — tune this against real query logs.
- BM25 currently indexes the full corpus per query via `scroll()`. This is fine at demo scale; for a large corpus, cache and refresh the index on ingest instead.
