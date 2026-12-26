"""
Validator agent — second node in the LangGraph graph.
 
Responsibilities:
  - Score retrieved chunks for relevance to the query using RAGAS
  - Set validation_passed based on VALIDATOR_THRESHOLD
  - On max retries reached, skip validation and pass through anyway
    (the Synthesiser will note low confidence in the answer)
"""

from __future__ import annotations
 
from typing import Any
 
from loguru import logger
 
from agentic_rag.core.config import get_settings
from agentic_rag.core.schemas import AgentStep, ValidationStatus
from agentic_rag.agents.state import GraphState
 

def make_validator_node(llm: Any):
    """
    Factor returning a langGraph-compatible validator node.
    Closes over the LLM needed for RAGAS scoring.
    """
    settings = get_settings()

    def validate(state: GraphState) -> dict:
        """
        Validator node.

        Reads: chunks, query, retrieval_attempts
        Writes: validation_passed, validation_status, validator_score, steps
        """

        chunks = state.get("chunks", [])
        query = state["query"]
        attempt = state.get("retrieval_attempts", 1)

        if attempt >= settings.max_retrieval_attempts:
            # Preserve the existing best-effort final attempt without claiming a pass.
            status = ValidationStatus.SKIPPED
            method, score = "max_attempts", None
        elif not chunks:
            status = ValidationStatus.FAILED
            method, score = "empty", None
        else:
            score = _score_context_relevance(query, chunks, llm)
            status = ValidationStatus.FAILED
            if score is None:
                # Keyword overlap may guide retry routing, never certify relevance.
                method = "keyword"
                if _keyword_heuristic(query, chunks) >= settings.validator_threshold:
                    status = ValidationStatus.SKIPPED
            else:
                method = "ragas"
                if score >= settings.validator_threshold:
                    status = ValidationStatus.PASSED

        logger.info(
            "Validator | method={} | status={} | score={}", method, status, score
        )
        return {
            "validation_passed": status == ValidationStatus.PASSED,
            "validation_status": status,
            "validation_score": round(score, 4) if score is not None else None,
            "validator_method": method,
            "steps": [
                AgentStep.VALIDATE_FAIL
                if status == ValidationStatus.FAILED else AgentStep.VALIDATE
            ],
        }

    return validate


def _score_context_relevance(
    query: str, chunks: list[dict[str, Any]], llm: Any,
) -> float | None:
    """Only report a valid RAGAS relevance score."""
    try:
        score = _ragas_score(query, chunks, llm)
        if 0.0 <= score <= 1.0:
            return score
    except Exception as exc:
        logger.warning("RAGAS scoring failed: {}", exc)
    return None


def _ragas_score(
    query: str,
    chunks: list[dict[str, Any]],
    llm: Any,
) -> float:
    """
    RAGAS context_relevancy: measures what fraction of each retrieved
    chunk is actually relevant to answering the query.
 
    We build a minimal RAGAS Dataset from the current chunks and run
    the metric in single-sample mode.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import ContextRelevance
    from langchain_core.language_models import BaseChatModel

    contexts = [chunk["chunk_text"] for chunk in chunks]
    sample = {
        "user_input": [query],
        "retrieved_contexts": [contexts],
    }
    dataset = Dataset.from_dict(sample)

    if not isinstance(llm, BaseChatModel):
        raise TypeError("RAGAS requires a LangChain BaseChatModel instance")

    metric = ContextRelevance()
    result = evaluate(
        dataset=dataset,
        metrics=[metric],
        llm=llm,
        raise_exceptions=False,
    )

    score = result[metric.name]

    if isinstance(score, (list, tuple)):
        score = score[0]
    return float(score)

def _keyword_heuristic(
    query: str,
    chunks: list[dict[str, Any]],
) -> float:
    """
    Simple fallback: what fraction of query tokens appear in the chunks.
    Not a substitute for RAGAS — only used when RAGAS errors out.
    """
    query_tokens = set(query.lower().split())
    if not query_tokens:
        return 0.0

    combined_text =  " ".join(c["chunk_text"] for c in chunks).lower()
    chunk_tokens = set(combined_text.split())

    overlap = query_tokens & chunk_tokens
    return round(len(overlap)/len(query_tokens),4)