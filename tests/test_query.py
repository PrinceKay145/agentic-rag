"""Offline FastAPI + real LangGraph regressions, with only synthetic evidence."""

import asyncio
import os
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx


def chunk(doc="A", text="Kite quota is 50 seats", score=0.9):
    return dict(
        doc_id=doc,
        source=doc + ".pdf",
        chunk_index=0,
        chunk_text=text,
        relevance_score=score,
        metadata={},
    )


class QueryTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, {}, clear=True))
        cls.enterClassContext(
            patch.dict(
                sys.modules,
                {
                    "mlflow": MagicMock(),
                    "datasets": SimpleNamespace(
                        Dataset=SimpleNamespace(from_dict=lambda data: data)
                    ),
                    "ragas": SimpleNamespace(),
                    "ragas.metrics": SimpleNamespace(faithfulness="faithfulness"),
                    "agentic_rag.storage.vector_store": SimpleNamespace(
                        get_vector_store=Mock()
                    ),
                },
            )
        )
        # Force new bindings even when another test has already imported the app.
        for name in list(sys.modules):
            if name == "agentic_rag" or name.startswith("agentic_rag."):
                if name != "agentic_rag.storage.vector_store":
                    del sys.modules[name]

        from agentic_rag.core import config

        cls.settings = config.Settings(_env_file=None)
        cls.enterClassContext(
            patch.object(config, "get_settings", return_value=cls.settings)
        )

    async def asyncSetUp(self):
        self.mlflow = sys.modules["mlflow"]
        self.mlflow.reset_mock()
        self.evaluate = Mock(return_value={"faithfulness": [0.95]})
        sys.modules["ragas"].evaluate = self.evaluate
        from agentic_rag.agents import validator
        from agentic_rag.api import dependencies, routes
        from agentic_rag.api.app import create_app
        from agentic_rag.graph.builder import build_graph
        from agentic_rag.storage.memory_store import DictMemoryStore
        from agentic_rag.tracking.mlflow_tracker import MLflowTracker

        self.score = self.enterContext(
            patch.object(validator, "_ragas_score", return_value=0.9)
        )
        self.store = Mock()
        self.search = self.store.similarity_search
        self.search.return_value = [chunk()]
        self.model = Mock()
        self.answer = "50 seats [1]"
        self.model.invoke.side_effect = lambda messages: SimpleNamespace(
            content="Kite seat limit" if len(messages) == 1 else self.answer
        )
        self.memory = DictMemoryStore()
        self.graph = build_graph(self.store, self.model)
        tracker = MLflowTracker(self.settings)
        self.enterContext(patch.object(routes, "log_request", tracker.log_request))
        app = create_app()
        app.dependency_overrides[dependencies.graph_dependency] = lambda: self.graph
        app.dependency_overrides[dependencies.memory_store_dependency] = lambda: (
            self.memory
        )
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://offline",
                trust_env=False,
            )
        )

    async def query(self, **kwargs):
        body = {"query": "Kite quota", **kwargs}
        result = await self.client.post("/query", json=body)
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    async def test_worker_reuses_store_for_graph_and_health(self):
        from agentic_rag.api import dependencies
        from agentic_rag.api.app import create_app, lifespan
        from agentic_rag.graph import builder
        from agentic_rag.storage import vector_store

        self.addCleanup(builder.get_graph.cache_clear)
        self.addCleanup(builder.get_default_vector_store.cache_clear)
        self.addCleanup(dependencies._redis_store.cache_clear)
        store = Mock()
        store.count.side_effect = [2, 3]
        factory = self.enterContext(
            patch.object(vector_store, "get_vector_store", return_value=store)
        )
        build = self.enterContext(patch.object(builder, "build_graph"))
        memory = self.enterContext(patch.object(dependencies, "get_memory_store"))
        self.enterContext(patch.object(self.settings, "memory_store", "redis"))
        app = create_app()
        async with lifespan(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://offline"
            ) as client:
                for expected in (2, 3):
                    response = await client.get("/health")
                    self.assertEqual(
                        response.json()["vector_store_doc_count"], expected
                    )
                    self.assertIs(
                        dependencies.memory_store_dependency(), memory.return_value
                    )
        factory.assert_called_once_with()
        build.assert_called_once_with(vector_store=store)
        memory.assert_called_once_with()
        self.settings.memory_store = "dict"
        dependencies.memory_store_dependency()
        dependencies.memory_store_dependency()
        self.assertEqual(memory.call_count, 3)

    async def test_supported(self):
        data = await self.query()
        self.assertEqual(data["answer"], "50 seats [1]")
        self.assertEqual(data["sources"][0]["doc_id"], "A")
        self.assertEqual(data["faithfulness_score"], 0.95)
        self.assertEqual(data["agent_trace"]["validation_status"], "passed")
        self.assertEqual(data["agent_trace"]["validator_method"], "ragas")

    async def test_empty_abstains_with_bounded_work(self):
        def empty(**kwargs):
            time.sleep(0.01)
            return []

        self.search.side_effect = empty
        data = await asyncio.wait_for(self.query(), timeout=2)
        self.assertIn("could not find", data["answer"])
        self.assertEqual(data["sources"], [])
        self.assertIsNone(data["faithfulness_score"])
        self.assertEqual(self.search.call_count, 3)
        self.assertEqual(self.model.invoke.call_count, 2)  # reformulations only
        self.assertGreaterEqual(data["latency_ms"], 25)

    async def test_retry_uses_only_new_evidence(self):
        self.search.side_effect = [[chunk("B", "Unrelated")], [chunk()]]
        self.score.side_effect = [0.1, 0.6]
        data = await self.query(top_k=1)
        self.assertEqual(
            [c.kwargs for c in self.search.call_args_list],
            [
                {"query": "Kite quota", "top_k": 1},
                {"query": "Kite seat limit", "top_k": 1},
            ],
        )
        self.assertEqual(
            data["agent_trace"]["steps"],
            [
                "retrieve",
                "validate_fail",
                "retrieve",
                "validate",
                "synthesise",
            ],
        )
        self.assertEqual([s["doc_id"] for s in data["sources"]], ["A"])
        self.assertNotIn("Unrelated", self.model.invoke.call_args.args[0][-1].content)

    async def test_lazy_reranker_reused_across_requests_and_retries(self):
        from agentic_rag.agents import retriever

        retriever._get_reranker.cache_clear()
        self.addCleanup(retriever._get_reranker.cache_clear)
        load = Mock()
        self.enterContext(
            patch.dict(
                sys.modules,
                {"sentence_transformers": SimpleNamespace(CrossEncoder=load)},
            )
        )
        await self.query()
        load.assert_not_called()
        self.enterContext(patch.object(self.settings, "rerank_top_k", 1))
        self.search.return_value = []
        await self.query()
        load.assert_not_called()
        self.search.return_value = [chunk("X", "Other"), chunk()]
        load.return_value.predict.side_effect = [[1, 2], [1, 2], [2, 1]]
        self.score.side_effect = [0.1, 0.9, 0.9]
        first = await self.query()
        second = await self.query(query="Other")
        load.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertEqual(load.return_value.predict.call_count, 3)
        self.assertEqual([s["doc_id"] for s in first["sources"]], ["A"])
        self.assertEqual([s["doc_id"] for s in second["sources"]], ["X"])
        self.assertEqual(second["sources"][0]["relevance_score"], 0.8808)

    async def test_exhaustion_is_explicit(self):
        self.score.return_value = 0.1
        data = await self.query()
        self.assertEqual(self.search.call_count, 3)
        trace = data["agent_trace"]
        self.assertEqual(trace["validation_status"], "skipped")
        self.assertIsNone(trace["validator_score"])
        self.assertEqual(trace["validator_method"], "max_attempts")
        self.assertIn("unverified", data["answer"].lower())

    async def test_conflicting_sources_keep_order(self):
        self.search.return_value = [chunk(), chunk("B", "Kite quota is 80 seats")]
        self.answer = "Reports conflict: 50 seats [1] versus 80 seats [2]."
        data = await self.query()
        self.assertEqual(data["answer"], self.answer)
        self.assertEqual([s["doc_id"] for s in data["sources"]], ["A", "B"])
        prompt = self.model.invoke.call_args.args[0][-1].content
        self.assertIn("[1] (A.pdf)\nKite quota is 50 seats", prompt)
        self.assertIn("[2] (B.pdf)\nKite quota is 80 seats", prompt)

    async def test_invalid_citations_and_malformed_source(self):
        for ref in ("[7]", "[0]", "[-1]", "[1] [2]", "", "[1] [bad]"):
            with self.subTest(ref=ref):
                self.answer = "900 seats " + ref
                data = await self.query()
                self.assertNotIn("900", data["answer"])
                self.assertIsNone(data["faithfulness_score"])
        self.search.return_value = [chunk("B", "Bad", 1.2), chunk()]
        self.answer = "50 seats [2]"
        data = await self.query()
        self.assertNotIn("[2]", data["answer"])
        self.evaluate.assert_not_called()

    async def test_code_and_links_are_not_citations(self):
        self.answer = "See [guide](https://example.invalid) for `[0, 1]` [1]."
        self.assertEqual((await self.query())["answer"], self.answer)
        self.answer = "900 seats [1](https://example.invalid)"
        self.assertNotIn("900", (await self.query())["answer"])

    async def test_model_error_is_not_a_citation_failure(self):
        self.model.invoke.side_effect = RuntimeError("offline")
        data = await self.query()
        self.assertIn("error occurred while generating", data["answer"])
        self.assertIsNone(data["faithfulness_score"])
        self.evaluate.assert_not_called()

    async def test_malformed_input_never_retrieves(self):
        for body in ({"query": "  "}, {"query": ""}, {"query": "Kite", "top_k": 0}):
            result = await self.client.post("/query", json=body)
            self.assertEqual(result.status_code, 422)
        self.search.assert_not_called()

    async def test_fallback_and_nonfinite_scores(self):
        self.search.return_value = [chunk("B", "Kite quota is unknown")]
        self.answer = "900 seats [7]"
        for error in (RuntimeError("offline"), float("nan"), float("inf")):
            with self.subTest(error=error):
                self.score.side_effect = [error]
                data = await self.query()
                trace = data["agent_trace"]
                self.assertEqual(trace["validation_status"], "skipped")
                self.assertEqual(trace["validator_method"], "keyword")
                self.assertIsNone(trace["validator_score"])
                self.assertNotIn("900", data["answer"])
                self.assertEqual(
                    self.mlflow.log_params.call_args.args[0]["validator_method"],
                    "keyword",
                )
                self.assertNotIn(
                    "validator_score", self.mlflow.log_metrics.call_args.args[0]
                )

    async def test_keyword_fallback_does_not_claim_validation(self):
        self.score.side_effect = RuntimeError("offline")
        data = await self.query()
        self.assertIn("Unverified", data["answer"])
        self.assertEqual(data["agent_trace"]["validator_method"], "keyword")
        self.assertEqual(data["agent_trace"]["retrieval_attempts"], 1)

    async def test_tracker_selects_experiment_once(self):
        self.mlflow.set_tracking_uri.assert_called_once_with(
            self.settings.mlflow_tracking_uri
        )
        self.mlflow.set_experiment.assert_called_once_with(
            self.settings.mlflow_experiment_name
        )
        self.mlflow.get_experiment_by_name.assert_not_called()
        self.mlflow.create_experiment.assert_not_called()

    async def test_nonfinite_faithfulness(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(value=value):
                self.evaluate.return_value = {"faithfulness": [value]}
                data = await self.query()
                self.assertIsNone(data["faithfulness_score"])
                self.assertNotIn(
                    "faithfulness_score", self.mlflow.log_metrics.call_args.args[0]
                )

    async def test_checkpoint_isolation(self):
        for i in range(3):
            data = await self.query(query=f"anonymous {i}")
            self.assertEqual(len(data["agent_trace"]["steps"]), 3)
        self.assertFalse(self.graph.checkpointer.storage)
        for key in ("one", "two", "one"):
            data = await self.query(session_id=key)
            self.assertEqual(len(data["agent_trace"]["steps"]), 3)
            self.assertEqual(self.memory.get(key)["last_answer"], self.answer)
            state = await self.graph.aget_state({"configurable": {"thread_id": key}})
            self.assertEqual(len(state.values["retrieval_history"]), 1)
        self.assertEqual(set(self.graph.checkpointer.storage), {"one", "two"})

    async def test_memory_checkpoints_at_turn_boundaries(self):
        from inspect import signature

        if "durability" not in signature(self.graph.ainvoke).parameters:
            self.skipTest("This LangGraph version only supports step checkpoints")
        self.score.side_effect = [0.1, 0.9, 0.9, 0.9]
        config = {"configurable": {"thread_id": "named"}}
        first = await self.query(session_id="named")
        self.assertEqual(first["agent_trace"]["retrieval_attempts"], 2)
        first_state = await self.graph.aget_state(config)
        self.assertEqual(len(first_state.values["retrieval_history"]), 2)
        self.assertEqual(first_state.values["sources"][0].doc_id, "A")
        self.assertEqual(first_state.values["validation_status"].value, "passed")
        self.assertEqual(first_state.values["steps"][-1].value, "synthesise")
        self.search.return_value = [chunk("B", "80 seats")]
        self.answer = "80 seats [1]"
        await self.query(session_id="named")
        history = [entry async for entry in self.graph.aget_state_history(config)]
        self.assertEqual(
            [x.values["answer"] for x in history], ["80 seats [1]", "50 seats [1]"]
        )
        self.assertEqual(len(history[0].values["retrieval_history"]), 1)
        with patch.object(self.settings, "checkpoint_each_step", True):
            await self.query(session_id="debug")
        debug = {"configurable": {"thread_id": "debug"}}
        snapshots = [entry async for entry in self.graph.aget_state_history(debug)]
        self.assertGreater(len(snapshots), 1)
