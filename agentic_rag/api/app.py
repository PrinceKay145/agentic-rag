"""
FastAPI application factory.
 
The lifespan handler warms up every singleton (graph, vector store,
tracker) at startup so the first request never pays the init cost.
"""
from __future__ import annotations
from contextlib import asynccontextmanager
from re import L
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from agentic_rag.api.routes import router
from agentic_rag.core.config import get_settings

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: warm up every singleton so first-request latency is clean.
    Shutdown: nothing to teardown (ChromaDB flushes on process exit).
    """
    logger.info("Starting up agentic-rag API...")
# Trigger cached singletons — order matters:
    # settings first, then storage, then graph (depends on storage)
    from agentic_rag.core.config import get_settings
    settings = get_settings()
    logger.info("Settings loaded | llm={} | vector_store={}", settings.llm_provider, settings.vector_store)
 
    from agentic_rag.storage.vector_store import get_vector_store
    vs = get_vector_store()
    logger.info("Vector store ready | docs={}", vs.count())
 
    from agentic_rag.storage.memory_store import get_memory_store
    get_memory_store()
    logger.info("Memory store ready")   
 
    from agentic_rag.graph.builder import get_graph
    get_graph()
    logger.info("Graph compiled and ready")
 
    from agentic_rag.tracking.mlflow_tracker import get_tracker
    get_tracker()
    logger.info("MLflow tracker ready")
 
    logger.info("Startup complete — ready to serve requests")
 
    yield
 
    logger.info("Shutting down...")

def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Agentic RAG",
        description=(
            "Multi-agent RAG system - Retriever, Validator, SYnthesiser - "
            "orchestrated with LangGraph. Swao vector store, LLM, and memory "
            " backends via environment variables."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc"
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],      # tighten in production
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix="")
 
    return app

app = create_app()
