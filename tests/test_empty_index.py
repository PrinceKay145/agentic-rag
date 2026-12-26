"""Exercise Chroma search without starting a database or an embedding model."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class EmptyIndexTests(unittest.TestCase):
    def test_empty_search_skips_work_and_notices_later_ingestion(self):
        fake_chroma = Mock()
        with patch.dict(
            sys.modules,
            {
                "chromadb": fake_chroma,
                "chromadb.config": SimpleNamespace(Settings=Mock()),
            },
        ):
            from agentic_rag.storage.vector_store import ChromaVectorStore

            store = ChromaVectorStore.__new__(ChromaVectorStore)
            store._embeddings = Mock()
            store._collection = Mock()
            store._collection.count.side_effect = [0, 1]
            self.assertEqual(store.similarity_search("first", 3), [])
            store._embeddings.embed_query.assert_not_called()
            store._collection.query.assert_not_called()

            store._collection.query.return_value = {
                "ids": [["a"]],
                "documents": [["evidence"]],
                "metadatas": [[{"source": "a.txt"}]],
                "distances": [[0.25]],
            }
            found = store.similarity_search("second", 3, {"lang": "en"})
            store._embeddings.embed_query.assert_called_once_with("second")
            self.assertEqual(store._collection.count.call_count, 2)
            args = store._collection.query.call_args.kwargs
            self.assertEqual(args["n_results"], 1)
            self.assertEqual(args["where"], {"lang": {"$eq": "en"}})
            self.assertEqual(found[0]["relevance_score"], 0.75)
