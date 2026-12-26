"""
Conditional edge functions for the LangGraph StateGraph.
 
A router reads the current state and returns a string that LangGraph
maps to the next node. Keeping routing logic here (separate from the
agents) means each agent stays focused on its own job, and the control
flow is auditable in one place.
"""
from __future__ import annotations
 
from loguru import logger
 
from agentic_rag.agents.state import GraphState
from agentic_rag.core.schemas import ValidationStatus
 
 
# ── Node name constants ───────────────────────────────────────────────────────
# Defined here so builder.py and router.py share the same strings —
# no magic literals scattered across files.
 
RETRIEVE = "retrieve"
VALIDATE = "validate"
SYNTHESISE = "synthesise"
END = "__end__"

def should_retry(state: GraphState) -> str:
    """
    Conditional edge: called after the Validator node.
 
    Returns:
        RETRIEVE   → validation failed and retries remain
        SYNTHESISE → validation passed (or skipped at max retries)
 
    This is the only place retry logic lives. The Validator itself just
    writes True/False into state — the decision to loop or proceed is
    made here, cleanly separated.
    """
    passed = state.get("validation_passed", False)
    attempts = state.get("retrieval_attempts", 0)
 
    # settings imported lazily to avoid circular imports at module load
    from agentic_rag.core.config import get_settings
    max_attempts = get_settings().max_retrieval_attempts
 
    if state.get("validation_status") == ValidationStatus.SKIPPED:
        return SYNTHESISE

    if passed:
        logger.debug(
            "Router | validation passed after {} attempt(s) → synthesise",
            attempts,
        )
        return SYNTHESISE
 
    if attempts >= max_attempts:
        logger.warning(
            "Router | max retries ({}) reached → synthesise with best-effort chunks",
            max_attempts,
        )
        return SYNTHESISE
 
    logger.info(
        "Router | validation failed | attempt {}/{} → retry retrieve",
        attempts,
        max_attempts,
    )
    return RETRIEVE