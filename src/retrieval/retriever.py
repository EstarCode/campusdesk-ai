"""Unified hybrid retriever combining semantic, BM25, and soft intent reranking."""

from pathlib import Path
from typing import List, Optional

from src.config import BM25_INDEX_PATH, EMBEDDING_MODEL_ID, EMBEDDINGS_INDEX_PATH, PASSAGES_PATH, TOP_K_PASSAGES
from src.document_processing.chunker import load_passages
from src.retrieval.bm25 import BM25Index
from src.retrieval.reranker import rerank_passages
from src.retrieval.semantic import SemanticIndex, format_passage_for_search
from src.schemas import RetrievedPassage


class HybridRetriever:
    """Retrieves top-K passages across all notices with sub-query fusion and soft intent prior."""

    def __init__(
        self,
        passages_path: Path = PASSAGES_PATH,
        embeddings_path: Path = EMBEDDINGS_INDEX_PATH,
        bm25_path: Optional[Path] = BM25_INDEX_PATH,
        embedding_model_id: str = EMBEDDING_MODEL_ID,
        rebuild: bool = False,
    ):
        self.passages_path = passages_path
        self.passages = load_passages(passages_path)
        self.semantic = SemanticIndex(
            passages=self.passages,
            index_path=embeddings_path,
            model_id=embedding_model_id,
            rebuild=rebuild,
        )
        search_texts = [format_passage_for_search(p) for p in self.passages]
        self.bm25 = BM25Index(
            passages=self.passages,
            search_texts=search_texts,
            index_path=bm25_path,
            rebuild=rebuild,
        )

    def retrieve(
        self,
        subqueries: List[str],
        predicted_intent: Optional[str] = None,
        top_k: int = TOP_K_PASSAGES,
        intent_bonus_weight: float = 0.08,
    ) -> List[RetrievedPassage]:
        if not subqueries:
            raise ValueError("At least one query string is required for retrieval.")

        dense_scores = [self.semantic.score_normalized(sq) for sq in subqueries]
        bm25_scores = [self.bm25.score_normalized(sq) for sq in subqueries]
        return rerank_passages(
            passages=self.passages,
            dense_scores_per_subquery=dense_scores,
            bm25_scores_per_subquery=bm25_scores,
            predicted_intent=predicted_intent,
            intent_bonus_weight=intent_bonus_weight,
            top_k=top_k,
        )


_RETRIEVER_INSTANCE: Optional[HybridRetriever] = None


def get_retriever(rebuild: bool = False) -> HybridRetriever:
    global _RETRIEVER_INSTANCE
    if _RETRIEVER_INSTANCE is None or rebuild:
        _RETRIEVER_INSTANCE = HybridRetriever(rebuild=rebuild)
    return _RETRIEVER_INSTANCE


def clear_retriever_cache() -> None:
    """Release cached retriever instance from memory."""
    global _RETRIEVER_INSTANCE
    _RETRIEVER_INSTANCE = None

