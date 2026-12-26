# Agentic RAG

Multi-agent retrieval-augmented generation system built with LangGraph, ChromaDB, and FastAPI.

Three agents — **Retriever**, **Validator**, **Synthesiser** — run inside a stateful LangGraph graph with a conditional retry loop: if retrieved context scores below threshold, the graph reformulates the query and retries before synthesising an answer.

---

## Architecture

```
POST /query
     │
     ▼
┌─────────────────────────────────────┐
│         LangGraph StateGraph        │
│                                     │
│  ┌──────────┐     ┌──────────────┐  │
│  │ Retriever│────▶│  Validator   │  │
│  │          │◀────│ (RAGAS score)│  │
│  └──────────┘     └──────┬───────┘  │
│   ChromaDB /             │ pass     │
│   Qdrant                 ▼          │
│                  ┌──────────────┐   │
│                  │ Synthesiser  │   │
│                  │ (grounded +  │   │
│                  │  citations)  │   │
│                  └──────┬───────┘   │
└─────────────────────────┼───────────┘
                          ▼
                     RAGResponse
                  (answer + sources
                  + trace + scores)
```

---

## Quickstart

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.com) running with `ollama pull mistral`

```bash
git clone https://github.com/PrinceKay145/agentic-rag
cd agentic-rag

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env

# ingest your documents
mkdir -p data/docs && cp your_docs/*.pdf data/docs/
python ingest.py --source data/docs/

# run
python main.py
```

API docs at `http://localhost:8000/docs`

---

## Offline development loop

From the repository root, run the query regressions in a fresh Python process.
The suite uses the actual API and graph with synthetic evidence and stubbed
external services. It needs no running model, vector database or provider key.

```bash
python -m unittest discover -s tests -p test_query.py
```

For a single change, append `-k checkpoint_isolation` or another test name
fragment. This avoids loading unrelated pytest plugins. Before opening a PR,
run `python -m pytest -q` to include the entire suite and pytest plugins.
Avoid reloading the suite in a long-lived interpreter because its fixtures
temporarily replace modules. These checks do not measure real model quality.

## Query example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is LoRA fine-tuning?", "session_id": "demo-1"}'
```

```json
{
  "query_id": "a3f9...",
  "answer": "LoRA (Low-Rank Adaptation) reduces trainable parameters by decomposing weight updates into low-rank matrices [1]. This enables fine-tuning of large models on consumer hardware [2].",
  "sources": [
    {"source": "lora_paper.pdf", "relevance_score": 0.91, "chunk_index": 4, "...": "..."}
  ],
  "faithfulness_score": 0.87,
  "agent_trace": {
    "steps": ["retrieve", "validate", "synthesise"],
    "retrieval_attempts": 1,
    "validation_status": "passed",
    "validator_score": 0.83
  },
  "latency_ms": 1243
}
```

---

## Swap table — dev to prod

Every layer is swappable via environment variable. No code changes required.

| Layer | Dev default | Production | Switch |
|---|---|---|---|
| Vector store | ChromaDB | Qdrant | `VECTOR_STORE=qdrant` |
| LLM | Ollama (Mistral 7B) | OpenAI GPT-4o | `LLM_PROVIDER=openai` |
| Embeddings | sentence-transformers | OpenAI text-embedding-3-small | `EMBEDDING_PROVIDER=openai` |
| Memory | Python dict | Redis | `MEMORY_STORE=redis` |
| Checkpointer | MemorySaver | SqliteSaver | `CHECKPOINTER=sqlite` |
| Reranker | disabled | cross-encoder/ms-marco-MiniLM | `RERANK_TOP_K=5` |

---

## Session checkpoint cost

On LangGraph versions with the durability option, named API requests using
the in-memory saver persist state at graph exit. This keeps the final state
and retry trace for each completed turn. Intermediate snapshots and mid-turn
recovery are unavailable in this mode. Set `CHECKPOINT_EACH_STEP=true` to
retain per-step checkpoints for debugging. Restart the worker after changing it.

Named session history still grows with the number of turns. Anonymous
requests do not persist checkpoints. Other savers, direct graph calls and
older LangGraph versions keep their existing durability behavior.

## Experiment tracking

Every request logs to MLflow automatically:

```bash
mlflow ui --backend-store-uri ./data/mlruns
```

Logged per request: `faithfulness_score`, `validator_score`, `top_chunk_score`, `retrieval_attempts`, `latency_ms`, `llm_provider`, `validation_status`.

---

## Project structure

```
agentic_rag/
├── core/         schemas, settings, provider factories, interfaces
├── storage/      ChromaDB + Redis backends (swap-ready)
├── agents/       retriever, validator, synthesiser + shared GraphState
├── graph/        LangGraph StateGraph builder + conditional router
├── tracking/     MLflow request logging
└── api/          FastAPI app, routes, dependency injection
ingest.py         document ingestion CLI (PDF, txt, md)
main.py           uvicorn entry point
```

---

## Roadmap

- [x] Core system — LangGraph graph + FastAPI + ChromaDB
- [ ] Qdrant migration — hybrid search (dense + BM25)
- [ ] Docker Compose — full stack in one command
- [ ] Reranker — cross-encoder benchmark vs. baseline
- [ ] Evaluation suite — 20-query RAGAS benchmark
- [ ] Test suite
