"""Build and persist dense embedding and BM25 retrieval indexes from processed passages."""

from pathlib import Path
from typing import List

from src.config import (
    BM25_INDEX_PATH,
    EMBEDDING_MODEL_ID,
    EMBEDDINGS_INDEX_PATH,
    PASSAGES_PATH,
    SOURCE_MANIFEST_PATH,
)
from src.document_processing.chunker import build_passages_from_sources
from src.retrieval.bm25 import BM25Index
from src.retrieval.semantic import SemanticIndex, format_passage_for_search
from src.schemas import PassageRecord


def rebuild_all_indexes(
    manifest_path: Path = SOURCE_MANIFEST_PATH,
    passages_path: Path = PASSAGES_PATH,
    embeddings_path: Path = EMBEDDINGS_INDEX_PATH,
    bm25_path: Path = BM25_INDEX_PATH,
    embedding_model_id: str = EMBEDDING_MODEL_ID,
) -> List[PassageRecord]:
    """Reparse raw notices, save passages.jsonl, and rebuild dense and BM25 indexes."""
    passages = build_passages_from_sources(manifest_path=manifest_path, output_path=passages_path)
    SemanticIndex(
        passages=passages,
        index_path=embeddings_path,
        model_id=embedding_model_id,
        rebuild=True,
    )
    BM25Index(
        passages=passages,
        search_texts=[format_passage_for_search(p) for p in passages],
        index_path=bm25_path,
        rebuild=True,
    )
    return passages
