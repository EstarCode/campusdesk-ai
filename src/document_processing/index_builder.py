"""Build and persist dense embedding and BM25 retrieval indexes from processed passages."""

import json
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
from src.retrieval.bm25 import tokenize_with_expansion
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
    bm25_payload = [
        {
            "passage_id": p.passage_id,
            "tokens": tokenize_with_expansion(format_passage_for_search(p)),
        }
        for p in passages
    ]
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    bm25_path.write_text(json.dumps(bm25_payload, indent=2), encoding="utf-8")
    return passages
