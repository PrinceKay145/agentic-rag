# Project plan — Agentic RAG

## What we built (Phase 1 — complete)

A fully working multi-agent RAG system, runnable locally in one command.

### Architecture
```
FastAPI  →  LangGraph StateGraph
               ├── Retriever   → ChromaDB (vector search)
               ├── Validator   → RAGAS (context relevance scoring)
               └── Synthesiser → Ollama/Mistral (grounded answer + citations)
```

### Files written
```
agentic-rag/
├── agentic_rag/
│   ├── core/
│   │   ├── schemas.py        Pydantic models: SourceChunk, AgentTrace, RAGResponse, MLflowPayload
│   │   ├── config.py         Settings (pydantic-settings), get_llm(), get_embeddings(), get_checkpointer()
│   │   └── interfaces.py     BaseVectorStore, BaseMemoryStore ABCs
│   ├── storage/
│   │   ├── vector_store.py   ChromaVectorStore + get_vector_store() factory
│   │   └── memory_store.py   DictMemoryStore + RedisMemoryStore + factory
│   ├── agents/
│   │   ├── state.py          GraphState TypedDict + initial_state()
│   │   ├── retriever.py      Retriever node: search, optional rerank, query reformulation on retry
│   │   ├── validator.py      Validator node: RAGAS context_relevancy + keyword fallback
│   │   └── synthesiser.py    Synthesiser node: grounded answer + faithfulness score + SourceChunk assembly
│   ├── graph/
│   │   ├── router.py         should_retry() conditional edge
│   │   └── builder.py        StateGraph construction + get_graph() singleton
│   ├── tracking/
│   │   └── mlflow_tracker.py MLflow logging per request (metrics, params, tags)
│   └── api/
│       ├── dependencies.py   FastAPI Depends() wrappers + optional API key auth
│       ├── routes.py         POST /query, GET /health
│       └── app.py            FastAPI factory + lifespan startup
├── main.py                   uvicorn entry point
├── ingest.py                 PDF/txt chunking + ingestion CLI
├── pyproject.toml            dependencies (dev + prod extras)
├── .env.example              all config documented with dev defaults
└── README.md                 quickstart
```

### Swap-ready decisions already locked in
| Layer | Dev (active) | Prod (ready to switch) | How to switch |
|---|---|---|---|
| Vector store | ChromaDB | Qdrant | `VECTOR_STORE=qdrant` |
| Memory | Python dict | Redis | `MEMORY_STORE=redis` |
| LLM | Ollama (Mistral 7B) | OpenAI / Anthropic | `LLM_PROVIDER=openai` |
| Embeddings | sentence-transformers | OpenAI text-embedding-3-small | `EMBEDDING_PROVIDER=openai` |
| Checkpointer | MemorySaver | SqliteSaver | `CHECKPOINTER=sqlite` |
| Reranker | disabled | cross-encoder/ms-marco-MiniLM | `RERANK_TOP_K=5` |

---

## What we are doing next (Phase 2 — production hardening)

### Step 1 — Qdrant migration
- Add `QdrantVectorStore(BaseVectorStore)` in `storage/qdrant_store.py`
- Implement hybrid search (dense + BM25 sparse) using Qdrant's native API
- Update `get_vector_store()` factory to return it when `VECTOR_STORE=qdrant`
- Add Qdrant service to `docker-compose.yml`

**Why now:** Hybrid search is the Retriever's biggest quality lever. BM25 catches exact-match queries (model names, paper titles) that dense search misses. ChromaDB can't do this cleanly.

### Step 2 — Docker Compose stack
Full local stack in one command:

```yaml
services:
  app:      # FastAPI + uvicorn workers
  qdrant:   # vector store
  redis:    # memory store
  mlflow:   # experiment tracking server
```

Switches the project from "runs locally" to "deployable anywhere."

### Step 3 — Cross-encoder reranker
- Enable by setting `RERANK_TOP_K=5` in `.env`
- Fetch top-20 from vector store, rerank to top-5 before Validator
- Benchmark: run 20 queries with reranker off vs on, compare `faithfulness_score` and `top_chunk_score` in MLflow

**Why:** This is a concrete before/after experiment that produces real numbers — exactly what the resume bullet needs.

### Step 4 — Evaluation suite
A dedicated `evaluate.py` script that:
- Loads a curated set of 20–30 query/ground-truth pairs
- Runs the full graph on each
- Logs RAGAS metrics (faithfulness, answer_relevancy, context_precision) to MLflow
- Produces a comparison table across model/retriever configurations

This is the bridge to the next portfolio project (LLM Evaluation Framework) — a significant chunk of the work overlaps.

---

## Final project target (Phase 3 — portfolio-ready)

### What the finished project demonstrates
1. **Multi-agent orchestration** — LangGraph StateGraph with conditional retry loop, not just a sequential chain
2. **Production swap pattern** — every backend swappable via env var, documented and working
3. **Inline eval** — RAGAS scoring on every request, logged to MLflow
4. **Hybrid search** — dense + BM25 sparse via Qdrant
5. **Grounded answers** — citations enforced by prompt, faithfulness scored post-synthesis
6. **Docker deployment** — full stack via `docker compose up`

### Resume bullet (target wording)
> "Built multi-agent RAG system with LangGraph featuring retrieval, validation, and synthesis agents with conditional retry logic; deployed via FastAPI with hybrid search (Qdrant), persistent memory, RAGAS inline evaluation, and MLflow experiment tracking"

### Repo structure additions still to write
```
agentic-rag/
├── storage/
│   └── qdrant_store.py       QdrantVectorStore with hybrid search
├── docker-compose.yml        app + qdrant + redis + mlflow
├── Dockerfile                multi-stage build
├── evaluate.py               batch eval script → MLflow experiment
├── tests/
│   ├── test_retriever.py
│   ├── test_validator.py
│   ├── test_graph.py         end-to-end with mock vector store
│   └── conftest.py           shared fixtures
└── notebooks/
    └── eval_results.ipynb    MLflow results → plots
```

### What a recruiter sees when they open the repo
1. `README.md` — clear architecture diagram, one-command quickstart, swap table
2. `docker compose up` — full stack starts, `/docs` opens, `/query` works
3. MLflow UI — experiment runs with faithfulness scores across configs
4. Clean git history — one commit per milestone, each demoable

---

## Milestone sequence

| Milestone | Target | Status |
|---|---|---|
| M1 — Core system working locally | Phase 1 complete | ✅ Done |
| M2 — Qdrant + hybrid search | storage/qdrant_store.py | ⬜ Next |
| M3 — Docker Compose stack | docker-compose.yml + Dockerfile | ⬜ |
| M4 — Reranker enabled + benchmarked | RERANK_TOP_K=5 + MLflow comparison | ⬜ |
| M5 — Evaluation suite | evaluate.py + 20-query test set | ⬜ |
| M6 — Tests | tests/ directory | ⬜ |
| M7 — Notebooks + README final | eval_results.ipynb | ⬜ |
| M8 — PR to Agentic Systems Tools repo | Open-source contribution | ⬜ |

M8 is the bonus move mentioned in `next_projects.md` — submitting the project as a PR to the 20k-star "Agentic Systems Tools" GitHub repo. Direct signal to recruiters browsing it.
