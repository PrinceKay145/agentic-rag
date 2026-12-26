"""
FastAPI dependency functions — injected into route handlers via Depends().
 
Keeping dependencies here means route handlers stay thin: they receive
fully initialised objects and focus only on request/response logic.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any
from fastapi import Depends, Header, HTTPException, status
from agentic_rag.core.config import get_settings
from agentic_rag.core.interfaces import BaseMemoryStore, BaseVectorStore
from agentic_rag.graph.builder import get_default_vector_store, get_graph
from agentic_rag.storage.memory_store import get_memory_store

def graph_dependency() -> Any:
    """Returns the compiled LangGraph graph (cached singleton)."""
    return get_graph()  

def vector_store_dependency() -> BaseVectorStore:
    """Returns the vector store instance (cached singleton)."""
    return get_default_vector_store()


@lru_cache(maxsize=1)
def _redis_store() -> BaseMemoryStore:
    return get_memory_store()


def memory_store_dependency() -> BaseMemoryStore:
    """Reuse the Redis pool, without extending the lifetime of local session data."""
    if get_settings().memory_store == "redis":
        return _redis_store()
    return get_memory_store()

def verify_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Optional API key guard
    when API_KEY is set in .env, every request must include the header: 
    X-API-KEY: <your-key>

    When API_KEY is blank(default), this dependency is a no-op and 
    all requests are accepted. Swap to required auth by setting API_KEY.
    """

    settings = get_settings()
    if not settings.auth_enabled:
        return
    if x_api_key:= settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
GraphDep = Annotated[Any, Depends(graph_dependency)]
VectorStoreDep = Annotated[BaseVectorStore, Depends(vector_store_dependency)]
MemoryStoreDep = Annotated[BaseMemoryStore, Depends(memory_store_dependency)]
AuthDep = Annotated[None, Depends(verify_api_key)]