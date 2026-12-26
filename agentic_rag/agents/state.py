"""
GraphState is the single shared data structure that flows through every 
node in the LangGraph graph. Every agent reads from it and returns a 
partial update - LangGraph merges updates automatically.

Rules: 
- All fields are optional with sensible defaults so any node can be 
the entry point withoout requiring upstram fields to be populated.
- Agents oly write fields they own. The Retriever write 'chunks';
the validator write 'validation_passed'; the Synthesiser write 'answer'.
- Never import agent modules here -  this file is imported by everything 
"""

from __future__ import annotations

from typing import Annotated, Any

from langgraph.graph import MessagesState
from sympy.interactive import session

from agentic_rag.core.schemas import AgentStep, SourceChunk, ValidationStatus

def _request_history(previous: list, update: list) -> list:
    """initial_state sends [] at turn start. Nodes append nonempty updates."""
    return previous + update if update else []


class GraphState(MessagesState):
    """
    Share state for the agentic RAG graph.

    inherits `messages: list[BaseMessage]` from MessagesState - 
    LangGraph appends to this list automatically on each node call,
    giving us th econversation buffer for free.

    All other fields are typed explicity below.
    """

    query: str
    """The user's original question. Set once at graph entry, never mutated."""

    session_id: str | None
    """
    Opaque session identifier. Present when the caller wants multi-turn memory.
    None for stateless single-turn queries.
    """

    top_k_override: int | None
    """
    Per-request retrievel count override. None means use the env default
    (RETRIEVAL_TOP_K). Set by the API Layer before graph invocation.
    """

    chunks: list[dict[str, Any]]
    """
    Raw chun dicts returned by the vector store - same shape as
    BaseVectorStore.similarity_search() output. The Validator reads these 
    to score relevance; the Synthesiser reads them to build the answer.

    Replaced each attempt. See retrieval_history for earlier batches.
    """

    retrieval_history: Annotated[list[list[dict[str, Any]]], _request_history]
    """
    Accumulates chunk batches across retry attempts.
    retrieveal_history[0] = first attempt, retrieval_history[1] = second, etc.
    The Synthesiser always uses the most recent batch (chunks), but 
    MLflow logging can inspect the full history.
    """

    validation_passed: bool
    """
    True -> Synthesiser proceeds with current chunks.
    False -> Router sends execution back to Retriever (up to max attempts).
    """
    
    validation_status: ValidationStatus
    """Detailed outcome - passed / failed / skipped."""

    validation_score: float | None
    """Last RAGAS context relevance score, if available."""

    validator_method: str | None

    retrieval_attempts: int
    """
    Number of times the Retriever node has run in this graph execution.
    Incremented by the Retriever on every call. The router uses this
    to enforce MAX_RETRIEVAL_ATTEMPTS.
    """

    steps: Annotated[list[AgentStep], _request_history]
    """
    Ordered execution log - every node appends its AgentStep enum value.
    The trace covers only this request, including retries.
    """

    answer:str
    """Final grounded answer with inline [N] citations. Set by Synthesiser."""

    faithfulness_score: float | None 
    """
    RAGAS faithfulness score for the final answer vs. used chunks.
    Distinct from validator_score: this is computed post-synthesis
    and logged to MLflow as the quality metric for the full response.
    """

    sources: list[SourceChunk]
    """
    Validated SourceChunk objects built from chunks by the Synthesiser.
    These map directly into RAGResponse.sources.
    """

    start_time_ms: float
    """Unix timestamp in milliseconds captured at graph entry. Used to compute latency_ms."""

def initial_state(
    query:str,
    session_id: str | None = None,
    top_k_override: int | None = None,
) -> dict[str, Any]:
    """
    Build the initial state dict passed to graph.invoke().
 
    Only fields that must be set before the first node runs are included
    here — all others are populated by their owning agent.
    """
    import time

    return {
        "query": query,
        "session_id": session_id,
        "top_k_override": top_k_override,
        "chunks":[],
        "retrieval_history":[],
        "validation_passed":False,
        "validation_status": ValidationStatus.SKIPPED,
        "validation_score": None,
        "validator_method": None,
        "retrieval_attempts": 0,
        "steps":[],
        "answer":"",
        "faithfulness_score": None,
        "sources":[],
        "start_time_ms": time.time() * 1000,
    }
    
