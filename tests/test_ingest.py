import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ingest


class IngestionTests(unittest.TestCase):
    def test_streaming_preserves_order_ids_and_overlap(self):
        store = Mock()
        batches = []
        store.add_documents.side_effect = lambda docs: batches.append(docs) or len(docs)
        factory = SimpleNamespace(get_vector_store=lambda: store)
        with (
            TemporaryDirectory() as directory,
            patch.dict(sys.modules, {"agentic_rag.storage.vector_store": factory}),
        ):
            path = Path(directory) / "sample.txt"
            text = "abc  def   " * 220
            path.write_text(text, encoding="utf-8")
            ingest.ingest(path, chunk_size=8, overlap=2)
            doc_id = ingest.doc_id_from_path(path)

        expected = [text[i : i + 8].strip() for i in range(0, len(text), 6)]
        expected = [part for part in expected if part]
        self.assertEqual(ingest.chunk_text(text, 8, 2), expected)
        self.assertGreater(len(batches), 1)
        self.assertTrue(all(0 < len(batch) <= 128 for batch in batches))
        docs = [doc for batch in batches for doc in batch]
        self.assertEqual([doc["chunk_text"] for doc in docs], expected)
        for i, doc in enumerate(docs):
            self.assertEqual(doc["chunk_index"], i)
            self.assertEqual(doc["doc_id"], doc_id)
            self.assertEqual(doc["metadata"]["file_size_bytes"], len(text.encode()))

    def test_invalid_window_before_store_initialization(self):
        for size, overlap in [(0, 0), (4, 4), (4, 5), (4, -1)]:
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    ingest.ingest(Path("unused"), size, overlap)
                with self.assertRaises(ValueError):
                    ingest.chunk_text("text", size, overlap)
