# Semantic Search: Hybrid RAG over PDFs

Ask questions about a PDF and get answers grounded in the document. The backend is a FastAPI service that retrieves with Weaviate hybrid search (vector + BM25), expands the question into several queries, reranks the candidates, and streams the answer over Server-Sent Events. A TanStack Start web app sits in front of it.

## What it does

- **Hybrid retrieval:** one Weaviate hybrid query per search, blending dense vector search and BM25 keyword search, scoped to a single document.
- **Query expansion:** an LLM rewrites the question three ways, each variant is retrieved separately, and results are merged and deduplicated by chunk ID.
- **Reranking:** a model scores each (question, chunk) pair and only the top chunks reach the LLM. If reranking fails, the fused candidates are used instead.
- **Streaming answers:** `/ask/stream` streams the response over SSE.
- **Semantic answer cache:** near-identical questions on the same document are answered from a PostgreSQL cache.
- **Multi-provider LLMs:** OpenAI, Google Gemini or OpenRouter, switched by config.
- **Observability:** Langfuse tracing, token counting and per-call cost estimates.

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
        Dedupe --> Rerank[Reranker]
        Rerank --> LLM[LLM generate]
        LLM --> Answer[Answer]
    end
```

## Repository layout

| Path | What is in it |
| --- | --- |
| [`rag/`](rag) | FastAPI backend: ingestion, hybrid retrieval, reranking, caching, tests. Start here, the [backend README](rag/README.md) has the setup steps and configuration. |
| [`web/`](web) | TanStack Start frontend. See the [web README](web/README.md) to run it. |

## Stack

Python, FastAPI, Weaviate, PostgreSQL, Alembic, sentence-transformers, Langfuse, TypeScript, TanStack Start.

## Quick start

```bash
git clone https://github.com/sachanritik1/semantic-search
cd semantic-search/rag
# follow rag/README.md: start PostgreSQL and Weaviate with docker compose, set .env, run the API
```

Then, for the frontend:

```bash
cd ../web
pnpm install
pnpm dev
```
