"""
Abstract base classes for every swappable backend. 

Roles:
- Agents import ONLY from here, never from storage/ directly.
- storage/ implementations inherit from these classes.
- Adding a new backend = create a new class in storage/, 
 implement these methods, update the factory in config.py. Zero changes elsewhere.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

# Vector Store

class BaseVectorStore(ABC):
    """
    Minimal interface the Retriever agent needs from a vector store.
    ChromaDB and Qdrant both implemennt this - the agent can't tell the difference.
    """

    @abstractmethod
    def similarity_search(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str,Any]]:
        """
        Search for the top_k most similar chunks to query.

        Returns a list of dicts, each with at minimum:
            {
                "doc_id": str,
                "source": str,
                "chunk_index": int,
                "chunk_text": str,
                "relevance_score": float, #0.0-1.0
                "metadata": dict
            }
        filters: optional key/value pairs applied as metadata pre-filters
                 (supported natively by Qdrant; emulated by ChromaDB).
        """
    
    @abstractmethod
    def add_documents(
        self, documents: list[dict[str, Any]],
    ) -> int:
        """
        Ingest a list of document dicts into the store.
 
        Each dict must contain:
            {
                "doc_id":      str,
                "source":      str,
                "chunk_index": int,
                "chunk_text":  str,       # full text, not the preview
                "metadata":    dict,      # arbitrary extra fields
            }
 
        Returns the number of chunks successfully stored.
        """
    
    @abstractmethod
    def count(self)-> int:
        """Return total number of chunks correctly in the collection."""
    
    @abstractmethod
    def delete_document(self, doc_id: str) -> int:
        """
        Delete all chunks for a given doc_id. 
        Returns the number of chunks deleted.
        """
    
    @abstractmethod
    def collection_exists(self) -> bool:
        """Return True if the collection has been initialised."""

# Memory/session store
class BaseMemoryStore(ABC):
    """
    Minimal interface for per-session memory.

    Short-term memory (conversation buffer) is managed by LangGraph's 
    checkpointer - this interface is for long-term user-level context 
    that persist across graphs run (preferences, past query summaries).
    """
    @abstractmethod
    def get(self, session_id: str) -> dict[str, Any] | None:
        """
        Retrieve stored context for session_id.
        Returns None if the session doesn't exist yet.
        """
    
    @abstractmethod
    def set(self, session_id: str, data: dict[str, Any]) -> None:
        """Overwrite (or create) the context for session_id."""
    
    @abstractmethod
    def update(self, session_id: str, data: dict[str, Any]) -> None:
        """
        Merge data into existing context for session_id.
        Creates the session if it doesn't exist.
        """
    
    @abstractmethod
    def delete(self, session_id: str) -> bool:
        """
        Delete the session. Return True id it existed, False if not found.
        """
    
    @abstractmethod
    def exists(self, session_id: str) -> bool:
        """Return True if a session with the ID exists."""