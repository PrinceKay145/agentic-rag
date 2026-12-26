"""
Logs every RAG request to MLflow as a nested run under the active 
experiment. Each request get its own child run keyed by query_id,
so you can filter, compare, and plot across hundreds of requests.

What gets logged per request:
Metrics -> faithfulness_score, validator_score validator_score, top_chunk_score,
retrieval_attempts, num_sources, latency_ms.
Params-> llm_provider, embedding_provider, vector_store,
validation_status, query (truncated).
Tags -> query_id, session_id (when present)

Usage: 
tracker = MLflowTracker()
tracker.log_request(response, settings)

Call once per request - fire-and-forget is fine since MLflow writes 
are fast for local file-based tracking.

"""

from __future__ import annotations

import contextlib
from typing import Any

import mlflow
from loguru import logger

from agentic_rag.core.config import Settings, get_settings
from agentic_rag.core.schemas import MLflowPayload, RAGResponse

class MLflowTracker:
    """
    Thin wrapper around the MLflow client.

    Initialised once at startup. Each log_request() call opens a 
    short-lived child run, writes metrics/params/tags, and closes it.
    """
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._setup()
    
    def _setup(self) -> None:
        """Configure MLflow tracking URI and set/create the experiment."""
        mlflow.set_tracking_uri(self._settings.mlflow_tracking_uri)

        experiment = mlflow.get_experiment_by_name(
            self._settings.mlflow_experiment_name
        )

        if experiment is None:
            mlflow.create_experiment(self._settings.mlflow_experiment_name)
            logger.info(
                "MLflow experiment create: {}",
                self._settings.mlflow_experiment_name,
            )
        mlflow.set_experiment(self._settings.mlflow_experiment_name)
        logger.info(
            "MLflowTracker ready | uri={} | experiment={}",
            self._settings.mlflow_tracking_uri,
            self._settings.mlflow_experiment_name,
        )
    def log_request(
        self,
        response: RAGResponse,
        settings: Settings | None = None,
    ) -> str | None:
        """
        Log a completed RAG request as a single MLflow child run.

        Args:
            response: The fully assembled RAGResponse from the API layer.
            settings: App settings for provider metadata. Uses cached
                      settings when None.
 
        Returns:
            The MLflow run_id string on success, or None on failure.
            Failures are logged as warnings — never raised — so a
            tracking error never breaks a user-facing request.
        """
        s = settings or self._settings
        payload = MLflowPayload.from_response(response, s)

        try: 
            return self._write_run(payload, response)
        except Exception as e:
            logger.warning("MLflow logging failed for query_id={} : {}", payload.query_id, e)
            return None
        
    def _write_run(self, payload: MLflowPayload, response: RAGResponse) -> str:
        """Open a child run, write everything, closeit, return run_id."""
        with mlflow.start_run(
            run_name=payload.query_id,
            nested=True,
        ) as run:
            self._log_metrics(payload)
            self._log_params(payload, response)
            self._log_tags(payload, response)

            logger.debug("MLflow run logged | run_id={}", run.info.run_id)
            return run.info.run_id
    def _log_metrics(self, payload: MLflowPayload) -> None:
        """Numeric metrics - these appear on MLflow's comparison charts."""
        metrics: dict[str, float] ={
            "latency_ms": float(payload.latency_ms),
            "retrieval_attempts": float(payload.retrieval_attempts),
            "num_scores": float(payload.num_scores),
        }

        # Optional floats — skip if None so MLflow doesn't receive NaN
        if payload.faithfulness_score is not None:
            metrics["faithfulness_score"] = payload.faithfulness_score
        if payload.validator_score is not None:
            metrics["validator_score"] = payload.validator_score
        if payload.top_chunk_score is not None:
            metrics["top_chunk_score"] = payload.top_chunk_score
 
        mlflow.log_metrics(metrics)
    def _log_params(self, payload: MLflowPayload, response: RAGResponse) -> None:
        """
        Categorical params -  used for filtering runs by provider, etc.
        MLflow params must not be strings and are capped at 500 chars.
        """
        mlflow.log_params({
            "llm_provider": payload.llm_provider,
            "embedding_provider": payload.embedding_provider,
            "vector_store": payload.vector_store,
            "validation_status": payload.validation_status,
            "validator_method": payload.validator_method or "unknown",
            "query": response.query[:200],      #truncate for readability,
        })

    def _log_tags(self, payload: MLflowPayload, response: RAGResponse) -> None:
        """Tags make runs searchable by query_id or session_id."""
        tags: dict[str, str] = {"query_id": payload.query_id}
        if response.session_id:
            tags["session_id"]=response.session_id
        mlflow.set_tags(tags)

_tracker: MLflowTracker | None = None

def get_tracker() -> MLflowTracker:
    """
    Returns the shared MLflowTracker instance.
    Initialised on first call, reused on subsequent calls.

    Not using @lru_cache here because MLflowTracker has no arguments
    and we want explicit control over initialisation order at startup.
    """
    global _tracker
    if _tracker is None:
        _tracker = MLflowTracker()
    return _tracker

def log_request(
    response: RAGResponse,
    settings: Settings | None = None,
) -> str | None:
    """
    Module-level shortcut - use this in the API Layer:

        from agentic_rag.tracking.mlflow_tracker import log_request
            log_request(response)
 
    Equivalent to get_tracker().log_request(response, settings).
    """
    return get_tracker().log_request(response, settings)