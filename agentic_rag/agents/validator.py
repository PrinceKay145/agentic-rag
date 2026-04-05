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

        # ── Max retries guard ─────────────────────────────────────────────────
        # If we've exhausted retries, skip validation and let Synthesiser
        # produce a best-effort answer with whatever chunks we have.

        if attempt >= settings.max_retrieval_attempts:
            logger.warning(
                "Validator | max retries({}) reached - skipping, pasing through", settings.max_retrieval_attempts,
            )
            return {
                "validation_passed": True,
                "validation_status":ValidationStatus.SKIPPED,
                "validation_score": None,
                "steps": [AgentStep.VALIDATE],
            }
        if not chunks:
            logger.warning("Validator | no chunks to validate - failing")
            return {
                "validation_passed": False,
                "validation_status": ValidationStatus.FAILED,
                "validation_score": 0.0,
                "steps": [AgentStep.VALIDATE_FAIL],
            }
        score = _score_context_relevance(query, chunks, llm)

        passed = score >= settings.validator_threshold

        logger.info(
            "Validator | score={:.3f} | threshold={:.2f} | passed={}",
            score,
            settings.validator_threshold,
            passed,
        )
        if passed:
            return {
                "validation_passed":True,
                "validation_status": ValidationStatus.PASSED,
                "validation_score": round(score, 4),
                "steps": [AgentStep.VALIDATE],
            }
        else:
            return {
                "validation_passed": False,
                "validation_status": ValidationStatus.FAILED,
                "validation_score": round(score, 4),
                "steps": [AgentStep.VALIDATE_FAIL],
            }
 
    return validate

def _score_context_relevance(
    query: str,
    chunks: list[dict[str, Any]],
    llm: Any,
) -> float:
    """
    Scores how relevant the retrieved chunks are to the query using
    RAGAS context_relevancy metric.
 
    Falls back to a simple keyword-overlap heuristic if RAGAS fails
    (e.g. RAGAS API change, network issue) so the graph never hard-crashes
    at the validation step.
 
    Returns a float in [0.0, 1.0].
    """
    try:
        return _ragas_score(query, chunks, llm)
    except Exception as e:
        logger.warning("RAGAS scoring failed: {} - failing back to keyword heuristic", e)
        return _keyword_heuristic(query, chunks)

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
    return float(score) if score is not None else 0.0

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