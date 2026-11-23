# Semantic Search — Hybrid RAG API

A FastAPI service for **retrieval-augmented generation (RAG)** over PDF documents. It indexes chunks in **Weaviate**, retrieves with Weaviate's native **hybrid query** (dense vector search + BM25 keyword search, blended by an `alpha` weight), reranks the candidates with a pair-scoring model, then asks an LLM to answer from the retrieved context.

Built as a learning and experimentation platform for hybrid retrieval, query expansion, reranking, and multi-provider LLM integration.

## Features

- **PDF ingestion** — upload a PDF, parse and clean the text, split it with a recursive character splitter (500 characters, 100 overlap), embed locally with [sentence-transformers](https://www.sbert.net/), and index in Weaviate
- **Hybrid retrieval** — one Weaviate hybrid query per search (vector + BM25, `HYBRID_ALPHA=0.5` by default), scoped to a single document
- **Query expansion** — an LLM generates 3 differently worded versions of the question; each is retrieved separately and the results are merged and deduplicated by chunk ID (best score wins)
- **Reranking** — a model scores each (question, chunk) pair; the top `RERANK_TOP_K` chunks go to the LLM. If reranking fails, the fused candidates are used instead
- **Streaming answers** — `/ask/stream` streams the answer over Server-Sent Events
- **Semantic answer cache** — repeated or near-identical questions on the same document are answered from a PostgreSQL cache (cosine similarity ≥ 0.92, 1 hour TTL)
- **Retriever comparison** — side-by-side dense vs sparse results, with optional LLM relevance scoring
- **Multi-provider LLMs** — OpenAI, Google Gemini, or OpenRouter (switch via config), with provider prompt caching and per-call cost estimates
- **Prompt templates** — reusable `.txt` templates for QA, summarization, and extraction
- **Observability and utilities** — Langfuse tracing, token counting, self-consistency sampling

## Architecture

```mermaid
flowchart LR
    subgraph ingest [Ingest path]
        PDF[PDF upload] --> Parse[Parse & clean]
        Parse --> Chunk[Chunk 500 / 100 overlap]
        Chunk --> Embed[Embed]
        Embed --> Weaviate[(Weaviate)]
    end

    subgraph query [Query path]
        Q[Question] --> Cache{Semantic cache}
        Cache -->|hit| Answer
        Cache -->|miss| Enhance[Query expansion: 3 queries]
        Enhance --> Hybrid[Weaviate hybrid search per query]
        Hybrid --> Weaviate
        Hybrid --> Dedupe[Merge & dedupe by chunk_id]
        Dedupe --> Rerank[Reranker: top 8]
        Rerank --> LLM[LLM generate]
        LLM --> Answer[Answer]
    end
```

| Component | Role |
|-----------|------|
| **Weaviate** | Stores chunks and embeddings; runs hybrid (vector + BM25) search |
| **PostgreSQL** | Semantic answer cache (`ask_cache_entries`), managed with Alembic migrations |
| **Embeddings** | Local `sentence-transformers/all-MiniLM-L6-v2` by default |
| **Reranker** | Hugging Face hosted model (`ibm-research/re2g-reranker-nq` by default) scoring query/chunk pairs |
| **LLM provider** | Answer generation, query expansion, comparisons |

## Prerequisites

- Python 3.11+
- Docker (for local PostgreSQL and Weaviate)
- API key for your chosen LLM provider
- Hugging Face token for the hosted reranker

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/sachanritik1/semantic-search
cd semantic-search/rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start PostgreSQL and Weaviate

```bash
docker compose up -d
alembic upgrade head
```

This brings up both services defined in `docker-compose.yml`:

- Postgres on `localhost:5432`
- Weaviate on `localhost:8080` (HTTP) and `:50051` (gRPC)

### 3. Configure environment

Create a `.env` file in `rag/`:

```env
# LLM provider: openai | gemini | openrouter
LLM_PROVIDER=openrouter

# Provider keys (set the one you use)
OPENROUTER_API_KEY=your-key-here
OPENROUTER_MODEL=openai/gpt-oss-120b:free

# OPENAI_API_KEY=...
# OPENAI_MODEL=gpt-4o

# GEMINI_API_KEY=...
# GEMINI_MODEL=gemini-3-flash-preview

# Vector store
WEAVIATE_URL=http://localhost:8080
WEAVIATE_COLLECTION_NAME=DocumentChunk

# Semantic answer cache (defaults match docker-compose.yml)
DATABASE_URL=postgresql+psycopg://semantic:semantic@localhost:5432/semantic_search
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
# Hugging Face token (embedding model downloads and the hosted reranker)
HF_TOKEN=
LANGFUSE_TRACING_ENABLED=true
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://us.cloud.langfuse.com
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

Open interactive docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 5. Run the web UI (optional)

In a second terminal, start the TanStack Start frontend (proxies API calls to port 8000 in dev):

```bash
cd web
pnpm install
pnpm dev
```

Open [http://localhost:3000](http://localhost:3000) for **Ingest**, **Ask**, and **Tools** pages.

For production builds, set `VITE_API_URL` to your public API origin and add that UI origin to `CORS_ORIGINS` in the API `.env` (default: `http://localhost:3000`).

Example `web/.env`:

```env
VITE_API_URL=http://127.0.0.1:8000
```

### 6. Ingest a document and ask a question

```bash
# Upload a PDF — the response includes a document_id
curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@./your-document.pdf"

# Ask a question about that document (hybrid RAG pipeline)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?", "document_id": "<document_id from /ingest>"}'
```

## API overview

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/ingest` | Upload and index a PDF; returns `document_id` |
| `POST` | `/ask` | Full RAG: expand → hybrid retrieve → dedupe → rerank → generate |
| `POST` | `/ask/stream` | Same pipeline, streamed over SSE |
| `POST` | `/enhance` | Generate expanded queries for a question (standalone) |
| `POST` | `/compare` | Compare dense vs sparse retriever results |
| `POST` | `/compare/llm` | Same as `/compare`, plus LLM relevance scores |
| `POST` | `/llm/test` | Send a raw prompt to the configured LLM |
| `POST` | `/prompt/test` | Render a template and call the LLM |
| `POST` | `/self-consistency` | Sample multiple answers and pick the best |
| `POST` | `/tokens/count` | Tokenize text and return token count |

### Request examples

**Ask (RAG)**

```json
POST /ask
{ "question": "Summarize the methodology section.", "document_id": "..." }
```

**Compare retrievers**

```json
POST /compare
{ "question": "revenue growth", "top_k": 5 }
```

**Test a prompt template**

```json
POST /prompt/test
{
  "template": "qa_over_context",
  "variables": {
    "context": "...",
    "question": "..."
  }
}
```

Available templates live in `app/prompt_templates/`: `qa_over_context`, `qa_cot`, `summarization`, `structured_extraction`.

## Project structure

```
web/                          # TanStack Start UI (Ingest, Ask, Tools)
rag/
├── app/
│   ├── main.py               # FastAPI app & router registration
│   ├── config.py             # Settings (env / .env)
│   ├── dependencies.py       # DI wiring for services
│   ├── api/                  # Routers and request/response schemas
│   ├── pipelines/            # Ingest, query (ask), compare, self-consistency
│   ├── domain/               # Retrieval, query enhancer, semantic cache, LLM service
│   ├── adapters/             # Weaviate store, reranker, embedder, PDF parser, LLM providers
│   ├── infrastructure/       # PostgreSQL setup; chunking, prompts, tokenization, IDs
│   └── prompt_templates/     # LLM prompt files
├── alembic/                  # Database migrations
├── tests/                    # Pytest unit tests
└── docs/improvement-plan.md  # Roadmap toward production hybrid RAG
```

## How `/ask` works

1. **Cache** — look for a near-identical earlier question on the same document in the semantic cache; on a hit, return the stored answer.
2. **Expand** — the query enhancer asks an LLM for 3 differently worded queries with the same intent.
3. **Retrieve** — each query runs one Weaviate hybrid search (dense + BM25, blended by `HYBRID_ALPHA`), filtered to the requested `document_id`.
4. **Dedupe** — results from all queries are merged by `chunk_id`, keeping the best score, and trimmed to `RETRIEVAL_TOP_K`.
5. **Rerank** — the reranker scores each (question, chunk) pair and selects up to `RERANK_TOP_K` chunks; on failure, the fused chunks are used.
6. **Generate** — only the answer-context chunks go into the prompt, and the LLM answers from them.

## Development

### Database migrations

```bash
docker compose up -d postgres
alembic upgrade head
```

### Run tests

```bash
pytest
```

### Configuration reference

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openrouter` | `openai`, `gemini`, or `openrouter` |
| `WEAVIATE_URL` | `http://localhost:8080` | Weaviate HTTP endpoint |
| `WEAVIATE_COLLECTION_NAME` | `DocumentChunk` | Collection name |
| `DATABASE_URL` | `postgresql+psycopg://semantic:semantic@localhost:5432/semantic_search` | PostgreSQL (semantic answer cache) |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `HF_TOKEN` | _(unset)_ | Hugging Face token for model downloads and the hosted reranker |
| `HYBRID_ALPHA` | `0.5` | Hybrid blend: 1.0 = pure vector, 0.0 = pure BM25 |
| `RETRIEVAL_TOP_K` | `10` | Candidates kept after merge and dedupe |
| `RERANK_MODEL_NAME` | `ibm-research/re2g-reranker-nq` | Reranker model |
| `RERANK_TOP_K` | `8` | Chunks passed to the LLM after reranking |
| `RERANK_MIN_RELEVANCE` | `4.0` | Relevance threshold applied to rerank scores |
| `ENHANCER_MODEL` | `openai/gpt-oss-20b` | Model used for query expansion |
| `ENABLE_REASONING` | `false` | Enable reasoning mode where supported |
| `PROMPT_CACHE_ENABLED` | `true` | Provider-native prompt prefix caching (OpenAI / Gemini / OpenRouter) |
| `PROMPT_CACHE_VERSION` | `v1` | Bump to invalidate provider prompt caches after changing system prompts |
| `LLM_PRICING_JSON_PATH` | _(unset)_ | Optional path to a JSON file overriding/extending built-in model pricing |
| `LANGFUSE_TRACING_ENABLED` | `true` | Langfuse SDK tracing toggle (set `false` to disable) |
| `LANGFUSE_HOST` | `https://us.cloud.langfuse.com` | Langfuse Cloud US endpoint |
| `DEFAULT_TENANT_ID` | `default` | Tenant namespace for multi-tenant prep |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated browser origins allowed to call the API |

### Cost tracking

Every LLM call routed through `LLMService` computes an estimated USD cost from
the provider-reported token usage and attaches it to `response.usage["cost"]`.
The `/ask` response surfaces this in its `usage` field, e.g.:

```json
{
  "usage": {
    "input_tokens": 1200,
    "cached_tokens": 1000,
    "output_tokens": 320,
    "cost": {
      "currency": "USD",
      "input_cost": 0.0005,
      "cached_input_cost": 0.00125,
      "output_cost": 0.0032,
      "total_cost": 0.00495,
      "savings_from_cache": 0.00125
    }
  }
}
```

Built-in pricing for common OpenAI, Gemini, Anthropic, and OpenRouter models
lives in `app/infrastructure/utils/llm_pricing.py`. To add or override a model
without touching code, point `LLM_PRICING_JSON_PATH` at a JSON file:

```json
{
  "my-custom-model": {
    "input": 1.0,
    "output": 3.0,
    "cached_input": 0.25
  }
}
```

Values are USD per 1M tokens. Unknown models silently skip cost estimation
(usage tokens still reported).

## Roadmap

See [docs/improvement-plan.md](docs/improvement-plan.md) for planned improvements: async ingest jobs, persistent sparse indexes, RRF fusion, idempotent upserts, and clearer ingest vs query API boundaries.
