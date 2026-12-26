"""
CLI script - chunks PDFs (or .txt files) and ingests them into the 
vector store. Safe to re-run; upsert makes it idempotent.

Usage:
    python ingest.py --source data/docs/
    python ingest.py --source data/docs/paper.pdf --chunk-size 512 --overlap 64
"""

from __future__ import annotations

import argparse
import hashlib
import time 
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

_BATCH_SIZE = 128

def _validate_window(chunk_size: int, overlap: int) -> None:
    if not 0 <= overlap < chunk_size:
        raise ValueError("Expected 0 <= overlap < chunk_size")


def _iter_chunks(text: str, chunk_size: int, overlap: int) -> Iterator[str]:
    for start in range(0, len(text), chunk_size - overlap):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            yield chunk


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Return overlapping character chunks for callers that need a list."""
    _validate_window(chunk_size, overlap)
    return list(_iter_chunks(text, chunk_size, overlap))


def extract_text(path: Path) -> str:
    """Extract raw text from a PDF or plain text file."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            return "\n".join(
                page.extract_text() or "" for page in reader.pages
            )
        except Exception as e:
            logger.error("Failed to read PDF {} : {}", path, e)
            return ""
    elif path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    else:
        logger.warning("Unsupported file type: {} - skipping", path.suffix)
        return ""
    
def doc_id_from_path(path: Path) -> str:
    """Stable doc_id derived from the file path - consistent across re-ingests."""
    return hashlib.md5(str(path.resolve()).encode()).hexdigest()[:12]

def ingest(
    source: Path,
    chunk_size: int = 512,
    overlap:int = 64,
) -> None:
    _validate_window(chunk_size, overlap)
    from agentic_rag.storage.vector_store import get_vector_store

    vector_store = get_vector_store()

    if source.is_dir():
        files =[
            f for f in source.rglob("*")
            if f.suffix.lower() in {".pdf", ".txt", ".md"}
        ]
    elif source.is_file():
        files = [source]
    else:
        logger.rror("Source path does not exist: {}", source)
        return
    
    if not files:
        logger.warning("No supported files found in {}", source)
        return
    
    logger.info("Found {} file(s) to ingest", len(files))
    t0 = time.time()
    total_chunks = 0

    for file_path in files:
        logger.info("Processing: {}", file_path.name)

        text = extract_text(file_path)
        if not text.strip():
            logger.warning("No text extracted from {} - skipping", file_path.name)
            continue
        doc_id = doc_id_from_path(file_path)
        file_size = file_path.stat().st_size
        documents = []
        stored = 0
        for i, chunk in enumerate(_iter_chunks(text, chunk_size, overlap)):
            documents.append({
                "doc_id": doc_id,
                "source": file_path.name,
                "chunk_index": i,
                "chunk_text": chunk,
                "metadata": {
                    "file_path": str(file_path),
                    "file_size_bytes": file_size,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                },
            })
            if len(documents) == _BATCH_SIZE:
                stored += vector_store.add_documents(documents)
                documents = []
        if documents:
            stored += vector_store.add_documents(documents)
        total_chunks += stored
        logger.info(
            " {} -> {} chunks ingested (doc_id={})",
            file_path.name,
            stored,
            doc_id,
        )
    elapsed = round(time.time() - t0, 2)
    logger.info(
        "Ingestion complete | {} file(s) | {} chunks | {}s | collection size: {}",
        len(files),
        total_chunks,
        elapsed,
        vector_store.count(),
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument(
        "--source", type=Path, required=True,
        help="Path to a file or directory of PDFs / text files.",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=512,
        help="Characters per chunk (default: 512).",
    )
    parser.add_argument(
        "--overlap", type=int, default=64,
        help="Overlap between consecutive chunks (default: 64).",
    )
    args = parser.parse_args()
    ingest(
        source=args.source,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )



        