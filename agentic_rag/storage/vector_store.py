"""
ChromaDB implementation of BaseVectorStore.

Swap to Qdrant later by:
1. Adding QdrantVectorStore(BaseVectorStore) in this file or a new file
2. Updating get_vector_store() below to return it when VECTOR_STORE=qdrant
3. Zero changes anywhere else in the codebase
"""

from __future__ import annotations

import uuid
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core import documents
from loguru import logger

from agentic_rag.core.config import Settings, get_embeddings, get_settings
from agentic_rag.core.interfaces import BaseVectorStore

# ChromaDB implementation

class ChromaVectorStore(BaseVectorStore):
    """
    Wraps ChromaDB's PersistentClient

    Embeddings are generated via the factory from config.py -  so swapping
    the embedding model(local -> OpenAI) requires only an env var change
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._embeddings = get_embeddings(self._settings)

        self._client = chromadb.PersistentClient(
            path=self._settings.chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self._settings.chroma_collection,
            metadata={"hnsw:space":"cosine"}, #cosine similarity
        )
        logger.info(
            "ChromaVectorStore ready | collection={} | docs = {}",
            self._settings.chroma_collection,
            self._collection.count(),
        )
    
    def similarity_search(
        self, 
        query: str, 
        top_k: int, 
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Embed query, run cosine search, return normalised result dicts.

        CHromaDB returns distances (lower = more similar for cosine space)m
        so we convert: relevance_score = 1 - distance.
        """
        count = self._collection.count()
        if count == 0:
            return []
        query_embedding = self._embeddings.embed_query(query)

        where_clause = self._build_where(filters) if filters else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results = min(top_k, count),
            where = where_clause,
            include=["documents", "metadatas", "distances"],
        )
        return self._parse_results(results)
    
    def add_documents(self, documents: list[dict[str, Any]]) -> int:
        """
        Embed and upsert a bath of document dicts.
        Uses upsert so re-ingesting the same doc_id+chunk_index is idempotent.
        """
        if not documents:
            return 0
        texts = [doc["chunk_text"] for doc in documents]
        embeddings = self._embeddings.embed_documents(texts)

        ids = [
            f"{doc['doc_id']}__chunk_{doc['chunk_index']}"
            for doc in documents
        ]
        metadatas =[
            {
                "doc_id": doc["doc_id"],
                "source": doc["source"],
                "chunk_index": doc["chunk_index"],
                **doc.get('metadata', {}),
            }
            for doc in documents
        ]
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        logger.debug("Upserted {} chunks into ChromaDB", len(documents))
        return len(documents)
    
    def count(self)-> int:
        return self._collection.count()

    def delete_document(self, doc_id:str) -> int:
        """Delete all chunks for a given doc_id via metadata filter."""
        results = self._collection.get(
            where = {"doc_id":{"$eq":doc_id}},
            include=[]
        )
        ids_to_delete = results.get("ids", [])
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            logger.info("Deleted {} chunks for doc_id={}", len(ids_to_delete), doc_id)
        return len(ids_to_delete)
    def collection_exists(self)-> bool:
        try:
            self._client.get_collection(self._settings.chroma_collection)
            return True
        except Exception:
            return False

    # Private helpers
    def _parse_results(self, results: dict)-> list[dict[str, Any]]:
        """Normalise raw ChromaDB query results into the standard shape."""
        parsed =[]
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for chroma_id, text, meta, dist in zip(ids, documents, metadatas, distances):
            relevance = max(0.0, min(1.0,1.0 -dist))
            parsed.append({
                "doc_id": meta.get("doc_id", chroma_id),
                "source": meta.get("source", "unknown"),
                "chunk_index": int(meta.get("chunk_index", 0)),
                "chunk_text": text,
                "relevance_score": round(relevance,4),
                "metadata": {
                    k: v for k, v in meta.items() if k not in {"doc_id", "source", "chunk_index"}
                }
            })
        return parsed

    @staticmethod
    def _build_where(filters: dict[str, Any]) -> dict:
        """Convert a flat {key: value} filter dict into ChromaBD's $eq clause format.
        Multiple keys become an $and condition"""
        conditions= [
            {key: {"$eq": value}} for key, value in filters.items()
        ]
        if len(conditions)==1:
            return conditions[0]
        return {"$and": conditions}
    
    #Factory

def get_vector_store(settings: Settings | None = None) -> BaseVectorStore:
    """
    Return the configured vector store backend.

    VECTOR_STORE = chroma -> ChromaVectorStore (default, no server needed)
    VECTOR_STORE = qdrant -> QdrantVectorStore (add when switching to prod)
    """
    s = settings or get_settings()

    if s.vector_store == "chroma":
        return ChromaVectorStore(s)
    
    if s.vector_store == "qdrant":
        # Uncomment when storage/qdrant_store.py is added:
        # from agentic_rag.storage.qdrant_store import QdrantVectorStore
        # return QdrantVectorStore(s)
        raise NotImplementedError(
            "Qdrant backend not yet implemented. "
            "Set VECTOR_STORE=chroma for local dev."
        )
    raise ValueError(f"Unknown VECTOR_STORE: {s.vector_store!r}")