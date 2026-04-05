"""
Long-term session memory backends.

DictMemoryStore -> dev default, in-process, lost on restart
RedisMemoryStore -> prod, persistent, TTL-aware, shared across workers

Note: short-term conversation buffer (message history within a graph run)
is handled by the LangGraph checkpointer in config.py - not here.
This store is for user-level context that survives across graph runs.
"""

from __future__ import annotations

import json
from threading import Lock
from typing import Any

from loguru import logger

from agentic_rag.core.config import Settings, get_settings
from agentic_rag.core.interfaces import BaseMemoryStore

# Dict

class DictMemoryStore(BaseMemoryStore):
    """
    In-process dict store. Thread-safe via a Lock.
    Data is lost when the process restarts - fine for local dev.
    """

    def __init__(self)-> None:
        self._store: dict[str, dict[str, Any]] = {}
        self._lock = Lock()
        logger.info("DictMemoryStore ready (in-process, non-persistent)")

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self._lock: 
            return self._store.get(session_id)
        
    def set(self, session_id:str, data: dict[str, Any]) -> None:
        with self._lock:
            self._store[session_id] = data
    
    def update(self, session_id: str, data: dict[str, Any])-> None:
        with self._lock:
            existing = self._store.get(session_id, {})
            self._store[session_id] = {**existing, **data}
        
    def delete(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._store:
                del self._store[session_id]
                return True
            return False
        
    def exists(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._store

# Redis implementation (prod)

class RedisMemoryStore(BaseMemoryStore):
    """
    Redis-backed session store.

    Each session is stored as a JSON string under key "session:{session_id}
    TTL defaults to 7 days -  configurable via ttl_seconds

    Swap from DictMemoryStore:
    1. pip install -e ".[prod]"
      2. Set MEMORY_STORE=redis in .env
      3. Zero code changes elsewhere
    """

    _DEFAULT_TTL= 60*60*24*7 # 7 days

    def __init__(
        self, 
        settings: Settings | None = None,
        ttl_seconds: int = _DEFAULT_TTL
    )-> None:
        try:
            import redis
        except ImportError as e:
            raise ImportError(
                "Redis backend requires the redis package."
                "Run: pip install -e '.[prod]'"
            ) from e
        
        s = settings or get_settings()
        self._client = redis.from_url(s.redis_url, decode_response = True)
        self._ttl = ttl_seconds

        self._client.ping()
        logger.info("RedisMemoryStore ready | url={} | ttl={}s", s.redis_url, ttl_seconds)
    
#helpers
    @staticmethod
    def _key(session_id: str) -> str:
        return f"session:{session_id}"
    
    def _get_raw(self, session_id:str)-> dict[str, Any] | None:
        raw = self._client.get(self._key(session_id))
        if raw is None:
            return None
        return json.loads(raw)
    
    def _set_raw(self, session_id:str, data: dict[str, Any]) -> None:
        self._client.setex(
            self._key(session_id),
            self._ttl, 
            json.dumps(data),
        )
    # BaseMemoryStore interface
    def get(self, session_id:str) -> dict[str, Any] | None:
        return self._get_raw(session_id)
    
    def set(self, session_id:str, data: dict[str, Any])-> None:
        self._set_raw(session_id, data)
    
    def update(self,session_id:str, data:dict[str, Any])-> None:
        existing = self._get_raw(session_id) or {}
        self._set_raw(session_id, {**existing, **data})
    
    def delete(self, session_id: str)-> bool:
        deleted = self._client.delete(self._key(session_id))
        return deleted > 0
    def exists(self, session_id: str)-> bool:
        return self._client.exists(self._key(session_id)) > 0
    
    # Factory

def get_memory_store(settings: Settings | None = None) -> BaseMemoryStore:
    """
    Returns the configured memory backend.

    MEMORY_STORE=dict -> DictMemoryStore (default,no deps)
    MEMORY_STORE=redis -> RedisMemoryStore (requires Redis running)
    """
    s = settings or get_settings()

    if s.memory_store == "dict":
        return DictMemoryStore()
    
    if s.memory_store == "redis":
        return RedisMemoryStore(s)
    raise ValueError(f"Unknown MEMORY_STORE: {s.memory_store!r}")

