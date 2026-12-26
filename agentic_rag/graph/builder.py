"""
Constructs and compiles the LangGraph StateGraph.
 
Graph topology:
                     ┌─────────────┐
    [START] ────────▶│   retrieve  │◀──────────────┐
                     └──────┬──────┘               │
                            │                      │ (validation failed
                            ▼                      │  + retries remain)
                     ┌─────────────┐               │
                     │   validate  │───────────────┘
                     └──────┬──────┘
                            │ (validation passed
                            │  or max retries)
                            ▼
                     ┌─────────────┐
                     │  synthesise │
                     └──────┬──────┘
                            │
                          [END]
 
The compiled graph is a single object that the API layer invokes per
request. Build it once at startup (via get_graph()) and reuse it.
"""

from __future__ import annotations
 
from functools import lru_cache
from typing import Any
 
from langgraph.graph import StateGraph, START, END
from loguru import logger
 
from agentic_rag.agents.state import GraphState
from agentic_rag.agents.retriever import make_retriever_node
from agentic_rag.agents.validator import make_validator_node
from agentic_rag.agents.synthesiser import make_synthesiser_node
from agentic_rag.core.config import get_settings, get_llm, get_checkpointer
from agentic_rag.core.interfaces import BaseVectorStore
from agentic_rag.graph.router import should_retry, RETRIEVE, VALIDATE, SYNTHESISE

def build_graph(
    vector_store: BaseVectorStore,
    llm: Any | None = None,
) -> Any:
    """
    Construct and compile the RAG StateGraph.
 
    Args:
        vector_store: An initialised BaseVectorStore implementation.
        llm:          Optional LLM override (useful for testing). If None,
                      get_llm() is called using the current settings.
 
    Returns:
        A compiled LangGraph graph (CompiledStateGraph) ready for invoke().
    """
    settings = get_settings()
    _llm = llm or get_llm(settings)
    checkpointer = get_checkpointer(settings)
 
    logger.info(
        "Building graph | llm={} | vector_store={} | checkpointer={}",
        settings.llm_provider,
        settings.vector_store,
        settings.checkpointer,
    )

    retriever_node = make_retriever_node(vector_store=vector_store, llm=_llm)
    validator_node = make_validator_node(llm=_llm)
    synthesiser_node = make_synthesiser_node(llm=_llm)

    graph = StateGraph(GraphState)
 
    graph.add_node(RETRIEVE, retriever_node)
    graph.add_node(VALIDATE, validator_node)
    graph.add_node(SYNTHESISE, synthesiser_node)

    # Entry: always start with retrieval
    graph.add_edge(START, RETRIEVE)
 
    # Retriever → Validator: always
    graph.add_edge(RETRIEVE, VALIDATE)
 
    # Validator → conditional: retry or proceed
    graph.add_conditional_edges(
        VALIDATE,
        should_retry,
        {
            RETRIEVE: RETRIEVE,
            SYNTHESISE: SYNTHESISE,
        },
    )
 
    # Synthesiser → END: always
    graph.add_edge(SYNTHESISE, END)

    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("Graph compiled successfully")
 
    return compiled

@lru_cache(maxsize=1)
def get_default_vector_store() -> BaseVectorStore:
    """The worker's graph and health route use the same initialized store."""
    from agentic_rag.storage.vector_store import get_vector_store

    return get_vector_store()


@lru_cache(maxsize=1)
def get_graph() -> Any:
    """
    Returns a cached compiled graph built with the default settings.
 
    Called once at FastAPI startup via the lifespan handler.
    The vector store is also initialised here — a single ChromaDB client
    is shared across all requests.
 
    To use a custom vector store (e.g. in tests), call build_graph()
    directly instead of get_graph().
    """
    return build_graph(vector_store=get_default_vector_store())

    