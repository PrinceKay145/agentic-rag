"""
Core Pydantic Schemas

All data that crosses a boundary (API in/out, agent state payload, MLflow logging) is typed here. Nothing else in this codebase defines its own data shapes - import from here.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

# Enums

class AgentStep(str, Enum):
    """Names of nodes in LangGraph graph - used in AgentTrace.steps."""
    RETRIEVE = "retrieve"
    VALIDATE = "validate"
    VALIDATE_FAIL = "validate_fail"
    SYNTHESISE = "synthesise"

class ValidationStatus(str, Enum):
    PASSED="passed"
    FAILED="failed"
    SKIPPED="skipped"       #reranker disabled or max retries reached

# Sub models

class SourceChunk(BaseModel):
    """A single retrieved document chunk, as returned by the Retrieval agent."""
    doc_id:str = Field(
        description="Unique identifier for the source document."
    )
    source:str = Field(
        description="Human-readable source label - filename, URL, or doc title."
    )
    chunk_index:int = Field(
        description="Position of this chunk within its source document (0-based)."
    )
    chunk_text:str = Field(
        description="Truncated chunk preview(~300 chars). Full text lives in the vector store."
    )
    relevance_score:float = Field(
        ge=0.0, le=1.0,
        description="Cosine similarity score from the vector store query (0-1)."
    )
    metadata:dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary metadata stored alongside the chunk (page number, section, etc.)."
    )
    @field_validator("chunk_text")
    @classmethod
    def truncated_preview(cls, v: str) -> str:
        """Keep chunk_text as a preview: full text stays in the vector store."""
        max_chars=400
        return v[:max_chars] + "..." if len(v) > max_chars else v

class AgentTrace(BaseModel):
    """Execution trace in every LangGraph graph - surfaced in every response"""
    steps: list[AgentStep] = Field(
        description="Ordered list of graph nodes visited, including retries"
    )
    retrieval_attempts: int = Field(
        ge=1,
        description="Total number of times Retrieval node was called"
    )
    validation_status: ValidationStatus = Field(
        description="Final Outcome of the Validation node"
    )
    validator_method: str | None = None
    validator_score: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="RAGAS context relevance for the last retrieval, when available."
    )
    validator_threshold: float = Field(
        description="Score threshold the Validator was configured with."
    )

# Request Models

class QueryRequest(BaseModel):
    """Payload for POST/Query."""
    query: str = Field(
        min_length=1, max_length=2000,
        description="The user's question."
    )
    session_id: str | None = Field(
        default=None,
        description=(
            "Opaque session identifier for multi-turn memory. "
            "Pass the same value across turns to maintain context. "
            "Omit for stateless single-turn queries."
        )
    )
    top_k: int | None = Field(
        default=None, ge=1, le=50,
        description="Override RETRIEVAL_TOP_K for this request. Uses env default when None."
    )

    @field_validator("query")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        value = v.strip()
        if not value:
            raise ValueError("Query cannot be blank")
        return value

# Response models

class RAGResponse(BaseModel):
    """Full response from POST/query."""

    query_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique ID for this request - use for MLflow lookup and debugging."
    )
    query: str = Field(
        description="The original query echoed back."
    )
    answer: str = Field(
        description=(
            "Synthesised answer with inline citations in [N] format. "
            "Each [N] maps to sources[N-1]."
        )
    )
    sources: list[SourceChunk] = Field(
        description="Ranked list of chunks used to generate the answer."
    )
    faithfulness_score: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="RAGAS faithfulness score for the answer vs. retrieved context."
    )
    agent_trace: AgentTrace = Field(
        description="Graph execution metadata - steps taken, retries, validation outcome."
    )
    latency_ms: int = Field(
        ge=0,
        description="End-to-end request latency in milliseconds."
    )
    session_id: str | None = Field(
        default=None,
        description="Session ID echo - present only when a session was active."
    )
    timestamp: datetime = Field(
        default_factory=lambda:datetime.now(timezone.utc),
        description="UTC timestamp of response generation."
    )

class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: str = "ok"
    uptime_seconds: float
    llm_provider: str
    embedding_provider: str
    vector_store: str
    vector_store_doc_count: int
    memory_store: str
    mlflow_tracking_uri: str
    version: str = "0.1.0"

# MLflow payload

class MLflowPayload(BaseModel):
    """
    Flat metrics + params extracted from a RAGResponse for MLflow logging.
    Kept separate so the tracking module never imports RAGResponse directly 
    - it receives this typed dict instead.
    """

    query_id: str
    faithfulness_score: float | None
    retrieval_attempts: int 
    validator_score: float | None
    validation_status: str
    validator_method: str | None = None
    top_chunk_score: float | None       #relevance_score of sources[0], if any
    num_scores:int 
    latency_ms:int
    llm_provider: str
    embedding_provider: str
    vector_store: str

    @classmethod
    def from_response(cls, response: RAGResponse, settings: Any) -> "MLflowPayload":
        """Build an MLflowPayload from a RAGResponse + the app Settings object."""
        top_score = response.sources[0].relevance_score if response.sources else None
        return cls(
            query_id=response.query_id,
            faithfulness_score=response.faithfulness_score,
            retrieval_attempts=response.agent_trace.retrieval_attempts,
            validator_score=response.agent_trace.validator_score,
            validator_method=response.agent_trace.validator_method,
            validation_status=response.agent_trace.validation_status,
            top_chunk_score=top_score,
            num_scores=len(response.sources),
            latency_ms=response.latency_ms,
            llm_provider=settings.llm_provider,
            embedding_provider=settings.embedding_provider,
            vector_store=settings.vector_store,
        )