""" 
Synthesiser agent — final node in the LangGraph graph.
 
Responsibilities:
  - Build a grounded answer from validated chunks with inline [N] citations
  - Compute a post-synthesis faithfulness score via RAGAS
  - Assemble the final sources list as SourceChunk objects
  - Write answer, faithfulness_score, and sources into state
"""

from __future__ import annotations
 
import re
from typing import Any
 
from loguru import logger
 
from agentic_rag.core.schemas import AgentStep, SourceChunk, ValidationStatus
from agentic_rag.agents.state import GraphState

_SYSTEM_PROMPT = """\
    You are a precise research assistant. Answer the user's queston using ONLY
    the provided context chunks. FOllow these rules stricly:

    1. Cite every factual claim using [N] notation, where N is the chunk number.
    2. If the context does not contain enough information to answer, say so clearly.
    3. Do not invent facts, add external knowledge, or speculate.
    4. Be concise — prefer 2–4 sentences per distinct point.
    5. If sources disagree, name the conflict and cite both positions.
    6. Never include a preamble like "Based on the context..." — start directly.
    """

_USER_TEMPLATE = """\
    Question: {query}
    
    Context chunks:
    {context}

    Answer (with inline [N] citations):"""
def make_synthesiser_node(llm: Any):
    """
    Factory returning a LangGraph-compatible synthesiser node.
    """

    def synthesise(state: GraphState) -> dict:
        """
        Synthesise node:

        Reads: query, chunks, validaton_status
        Writes: answer, faithfulness_score, sources, steps
        """
        query = state["query"]
        chunks = state.get("chunks", [])
        validation_status = state.get("validation_status", ValidationStatus.SKIPPED)

        logger.info(
            "Synthesiser | chunks={} | validation_status={}",
            len(chunks),
            validation_status.value,
        )
        # Never renumber evidence by silently dropping a malformed chunk.
        sources = _build_sources(chunks)
        if not chunks or len(sources) != len(chunks):
            logger.warning("Synthesiser | missing or malformed source evidence")
            return {
                "answer": (
                    "I could not find relevant information to answer your question. "
                    "Please try rephrasing or providing more context."
                ),
                "faithfulness_score": None,
                "sources": [],
                "steps": [AgentStep.SYNTHESISE],
            }
 
        # ── Build context string with numbered citations ───────────────────────
        context_str = _build_context(chunks)
 
        # ── Generate answer ───────────────────────────────────────────────────
        answer = _generate_answer(llm, query, context_str)
        if answer is None:
            answer = "An error occurred while generating the answer. Please try again."
            faithfulness = None
        elif not _valid_citations(answer, len(sources)):
            answer = "I could not verify the answer against the available sources."
            faithfulness = None
        else:
            faithfulness = _score_faithfulness(query, answer, chunks, llm)
            if validation_status == ValidationStatus.SKIPPED:
                answer = "Unverified context. " + answer
        logger.info("Synthesiser | faithfulness_score={}", faithfulness)
 
        return {
            "answer": answer,
            "faithfulness_score": faithfulness,
            "sources": sources,
            "steps": [AgentStep.SYNTHESISE],
        }
 
    return synthesise
# ── Context builder ───────────────────────────────────────────────────────────
 
 
def _valid_citations(answer: str, count: int) -> bool:
    """Check [N] references against the exact ordered prompt sources."""
    # Inline code and Markdown links are not evidence references.
    answer = re.sub(r"`[^`]*`|\[[^\[\]\n]*\]\([^)\n]*\)", "", answer)
    references = re.findall(r"\[([0-9]+)\]", answer)
    remaining = re.sub(r"\[[0-9]+\]", "", answer)
    valid = {str(i) for i in range(1, count + 1)}
    return (
        bool(references)
        and "[" not in remaining and "]" not in remaining
        and set(references) <= valid
    )


def _build_context(chunks: list[dict[str, Any]]) -> str:
    """
    Format chunks into a numbered context block for the prompt.
    [1] maps to sources[0] in the final response.
    """
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        source_label = chunk.get("source", "unknown")
        text = chunk.get("chunk_text", "").strip()
        lines.append(f"[{i}] ({source_label})\n{text}")
    return "\n\n".join(lines)
 
 
# ── Answer generation ─────────────────────────────────────────────────────────
 
 
def _generate_answer(llm: Any, query: str, context: str) -> str | None:
    """
    Call the LLM with the system prompt + numbered context and return
    the raw answer string.
    """
    from langchain_core.messages import HumanMessage, SystemMessage
 
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=_USER_TEMPLATE.format(
            query=query,
            context=context,
        )),
    ]
 
    try:
        response = llm.invoke(messages)
        return response.content.strip()
    except Exception as e:
        logger.error("Synthesiser LLM call failed: {}", e)
        return None
 
 
# ── Post-synthesis faithfulness scoring ───────────────────────────────────────
 
 
def _score_faithfulness(
    query: str,
    answer: str,
    chunks: list[dict[str, Any]],
    llm: Any,
) -> float | None:
    """
    RAGAS faithfulness: measures what fraction of claims in the answer
    are supported by the retrieved context.
 
    Returns None on failure so the response is still returned — a scoring
    error should never block the user from getting their answer.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness
 
        contexts = [chunk["chunk_text"] for chunk in chunks]
 
        sample = {
            "question": [query],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truth": [""],
        }
        dataset = Dataset.from_dict(sample)
 
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness],
            llm=llm,
            raise_exceptions=False,
        )
 
        score = result["faithfulness"]
        if isinstance(score, (list, tuple)):
            score = score[0]
 
        value = float(score)
        return round(value, 4) if 0.0 <= value <= 1.0 else None
 
    except Exception as e:
        logger.warning("Post-synthesis faithfulness scoring failed: {}", e)
        return None
 
 
# ── Source builder ────────────────────────────────────────────────────────────
 
 
def _build_sources(chunks: list[dict[str, Any]]) -> list[SourceChunk]:
    """
    Convert raw chunk dicts into validated SourceChunk Pydantic objects.
    Preserves the ordering that maps to inline [N] citations in the answer.
    """
    sources = []
    for chunk in chunks:
        try:
            sources.append(SourceChunk(
                doc_id=chunk.get("doc_id", "unknown"),
                source=chunk.get("source", "unknown"),
                chunk_index=chunk.get("chunk_index", 0),
                chunk_text=chunk.get("chunk_text", ""),
                relevance_score=chunk.get("relevance_score", 0.0),
                metadata=chunk.get("metadata", {}),
            ))
        except Exception as e:
            logger.warning("Failed to build SourceChunk from {}: {}", chunk, e)
 
    return sources