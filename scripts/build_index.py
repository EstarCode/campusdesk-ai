"""Rebuild passages.jsonl and persist dense + BM25 indexes under indexes/."""

from src.document_processing.index_builder import rebuild_all_indexes
from src.pipeline.query_planner import plan_query
from src.retrieval.retriever import clear_retriever_cache, get_retriever


def main() -> None:
    passages = rebuild_all_indexes()
    clear_retriever_cache()
    retriever = get_retriever(rebuild=False)
    qplan = plan_query("I fit still apply on 12 June? Which paper I need carry?")
    sample = retriever.retrieve(qplan.subqueries, predicted_intent="deadlines")
    print(f"Rebuilt {len(passages)} passages and retrieval indexes.")
    for rp in sample:
        print(f"  Rank {rp.rank}: {rp.passage.passage_id} (score={rp.score})")


if __name__ == "__main__":
    main()
