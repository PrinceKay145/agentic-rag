"""
Retriever agent - first node in the LangGraph graph.

Responsibilities:
- Embed the query and fetch top-k chunks from the vector store
- Optional rerank via cross-encoder (enabled by RERANK_TOP_K > 0)
- Increment retrieval_attempts and append to retrieval_history
-On retry loops, reformulate the query slightly to avoid returning 
the same chunks the Validator already rejected
"""

from __future__ import annotations

from functools import lru_cache
from threading import Lock
from typing import Any

from loguru import logger

from agentic_rag.core.config import get_settings
from agentic_rag.core.interfaces import BaseVectorStore
from agentic_rag.core.schemas import AgentStep
from agentic_rag.agents.state import GraphState

_REFORMULATION_PROMPT = """\
    The following query did not return sufficiently relevant results.
    Rephrase it to be more specific, using different keywords where possible.
    Return ONLY the reformulated query - no explanation, no preamble.
    
    Original query: {query}
    Attempt number: {attempt}
    """

def make_retriever_node(
    vector_store: BaseVectorStore,
    llm: Any,
):
    """
    Factory that closes over the vector store and LL, returning a 
    LangGraph-compatible node function.

    Using a factory (rather than a class) keeps the node signature clean:
    LangGraph expects (state: GraphState) -> dict.
    """

    settings = get_settings()

    def retrieve(state: GraphState) -> dict:
        """
        Retriever node.

        Reads: query, retrieval_attempts, top_k_override
        Writes: chunks, retrieval_history, retrieval_attemps, steps
        """
        attempt = state.get("retrieval_attempts", 0)
        query = state["query"]
        top_k = state.get("top_k_override") or settings.retrieval_top_k

        if attempt > 0:
            query = _reformulate_query(llm, query, attempt)
            logger.info(
                "Retriever retry {} | reformulated query: {!r}",
                attempt,
                query,
            )
        logger.info(
            "Retriever | attempt={} | top_k={} | query={!r}",
            attempt + 1,
            top_k,
            query[:80],
        )

        chunks = vector_store.similarity_search(query=query, top_k=top_k)
        if settings.reranker_enabled and chunks:
            chunks = _rerank(query, chunks, settings.rerank_top_k)
            logger.debug("Reranked to top {} chunks", len(chunks))
        
        logger.info(
            "Retriever | found {} chunks | top score={:.3f}",
            len(chunks),
            chunks[0]["relevance_score"] if chunks else 0.0,
        )
 
        return {
            "chunks": chunks,
            "retrieval_history": [chunks],      # operator.add appends this batch
            "retrieval_attempts": attempt + 1,
            "steps": [AgentStep.RETRIEVE],      # operator.add appends to trace
        }
 
    return retrieve

# Serialize cold loads and predictions on the single worker-local model.
_reranker_lock = Lock()


@lru_cache(maxsize=1)
def _get_reranker():
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        raise ImportError(
            "Reranking requires sentence-transformers. "
            "It should already be installed - check your environment."
        ) from e
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _rerank(
    query: str,
    chunks: list[dict[str, Any]],
    top_k:int,

) -> list[dict[str, Any]]:
    """
    Cross-encoder reranker - scores each (query, chunk) pair and returns
    the top_k highest-scoring chunks.

    Load the cross-encoder only on the first nonempty reranking request.
    """
    pairs = [(query,chunk["chunk_text"]) for chunk in chunks]
    with _reranker_lock:
        scores = _get_reranker().predict(pairs)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True,
    )
    # Overwrite relevance_score with the cross-encoder score (normalised 0–1)
    # CrossEncoder scores are logits — apply sigmoid for 0–1 range
    import math
    reranked = []
    for chunk, raw_score in ranked[:top_k]:
        normalised = 1/(1+math.exp(-raw_score))
        reranked.append({**chunk, "relevance_score":round(normalised, 4)})
    return reranked

def _reformulate_query(llm: Any, original_query:str, attempt: int) -> str:
    """
    Ask the LLM to rephrae the query when the Validator rejected the 
    previous retrieval. Returns the reformulated query string.
    """
    from langchain_core.messages import HumanMessage

    prompt = _REFORMULATION_PROMPT.format(
        query=original_query,
        attempt=attempt,

    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        reformulated = response.content.strip()

        if reformulated and len(reformulated) < 500:
            return reformulated
    except Exception as e:
        logger.warning("Query reformation failed : {} - using original", e)
    return original_query
