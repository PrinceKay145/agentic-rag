"""
Route handlers for the agentic RAG API.
 
POST /query  → run the LangGraph graph, return RAGResponse
GET  /health → system status and component info
"""

from __future__ import annotations

import time
from inspect import signature

from fastapi import APIRouter
from loguru import logger
from agentic_rag.agents.state import initial_state
from agentic_rag.core.config import get_settings
from agentic_rag.core.schemas import (
    AgentTrace,
    HealthResponse,
    QueryRequest,
    RAGResponse,
    ValidationStatus,
)
from agentic_rag.tracking.mlflow_tracker import log_request
from agentic_rag.api.dependencies import AuthDep, GraphDep, MemoryStoreDep, VectorStoreDep

router = APIRouter()

@router.post(
    "/query",
    response_model=RAGResponse,
    summary = "Run the agentic RAG pipeline",
    description=(
        "Acceots a natural naguage query, runs it through the "
        "Retrieiver -> Validator -> SYnthesiser graph, and returns a "
        "grounded answer with citations and execution metadata." 
    ),
)
async def query(
    request:QueryRequest,
    _auth: AuthDep,
    graph: GraphDep,
    memory_store: MemoryStoreDep,
)-> RAGResponse:
    settings = get_settings()
    logger.info(
        "POST /query | session_id={} | query={!r}",
        request.session_id,
        request.query[:80],
    )

    memory_context: dict={}
    if request.session_id:
        stored = memory_store.get(request.session_id)
        if stored:
            memory_context = stored
            logger.debug("Loaded memory for session_id={}", request.session_id)
    state=initial_state(
        query=request.query,
        session_id=request.session_id,
        top_k_override=request.top_k,
    )    
    if memory_context:
        state.update(memory_context)
    
    config = None
    options = {}
    if request.session_id:
        config = {"configurable": {"thread_id": request.session_id}}
        if (
            settings.checkpointer == "memory"
            and not settings.checkpoint_each_step
            and "durability" in signature(graph.ainvoke).parameters
        ):
            options["durability"] = "exit"
    else:
        # Keep the shared session graph intact without persisting anonymous turns.
        graph = graph.copy(update={"checkpointer": None})

    t0 = time.perf_counter()
    final_state = await graph.ainvoke(state, config=config, **options)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "Graph complete | latency={}ms | steps={}",
        latency_ms,
        [s.value for s in final_state.get("steps", [])],
    )

    if request.session_id:
        memory_store.update(
            request.session_id,
            {"last_query": request.query, "last_answer": final_state.get("answer","")},
        )
    response = _build_response(request, final_state, latency_ms)
    log_request(response, settings)
    return response

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
)
async def health(
    vector_store: VectorStoreDep,
)-> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        uptime_seconds=_uptime(),
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        vector_store=settings.vector_store,
        vector_store_doc_count=vector_store.count(),
        memory_store=settings.memory_store,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
    )

def _build_response(
    request: QueryRequest,
    final_state: dict,
    latency_ms: int,
) -> RAGResponse:
    """Assemble a RAGResponse from the completed graph state."""
    steps = final_state.get("steps", [])
    attempts = final_state.get("retrieval_attempts", 1)
    v_status = final_state.get("validation_status", ValidationStatus.SKIPPED)
    v_score = final_state.get("validation_score")
    settings = get_settings()
 
    agent_trace = AgentTrace(
        steps=steps,
        retrieval_attempts=attempts,
        validation_status=v_status,
        validator_score=v_score,
        validator_method=final_state.get("validator_method"),
        validator_threshold=settings.validator_threshold,
    )
 
    return RAGResponse(
        query=request.query,
        answer=final_state.get("answer", ""),
        sources=final_state.get("sources", []),
        faithfulness_score=final_state.get("faithfulness_score"),
        agent_trace=agent_trace,
        latency_ms=latency_ms,
        session_id=request.session_id,
    )
 
 
_start_time = time.time()
 
 
def _uptime() -> float:
    return round(time.time() - _start_time, 1)