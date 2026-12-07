"""End-to-end CampusDesk AI pipeline orchestrator."""

import time
from typing import Optional

from src.amendments.resolver import resolve_amendments
from src.classification.classifier import get_classifier
from src.config import DEFAULT_DEPLOYED_CLASSIFIER, TOP_K_PASSAGES
from src.generation.answer_generator import get_generator
from src.grounding.citation_validator import validate_and_clean_citations
from src.pipeline.query_planner import plan_query
from src.retrieval.retriever import get_retriever
from src.schemas import AssistantResponse, ReplyLanguage


def answer_question(
    query: str,
    reply_language: ReplyLanguage = "English",
    classifier_choice: str = DEFAULT_DEPLOYED_CLASSIFIER,
    generator_model_id: Optional[str] = None,
    response_mode: Optional[str] = None,
    use_subquery_fusion: bool = True,
    intent_bonus_weight: float = 0.08,
) -> AssistantResponse:
    """Execute plan -> classify -> retrieve top-3 -> resolve amendments -> generate -> validate citations."""
    total_start = time.perf_counter()

    qplan = plan_query(query, use_subquery_fusion=use_subquery_fusion)
    classifier = get_classifier(classifier_choice)
    intent_pred = classifier.predict(qplan.original_query)

    retriever = get_retriever()
    top_passages = retriever.retrieve(
        subqueries=qplan.subqueries,
        predicted_intent=intent_pred.label,
        top_k=TOP_K_PASSAGES,
        intent_bonus_weight=intent_bonus_weight,
    )

    amendment_notes = resolve_amendments(top_passages)

    generator = get_generator(generator_model_id, response_mode=response_mode)
    raw_grounded = generator.generate(
        query=qplan.original_query,
        reply_language=reply_language,
        top_passages=top_passages,
        amendment_notes=amendment_notes,
        subqueries=qplan.subqueries,
    )
    validated = validate_and_clean_citations(raw_grounded, top_passages)

    total_ms = (time.perf_counter() - total_start) * 1000.0
    return AssistantResponse(
        query=qplan.original_query,
        reply_language=reply_language,
        query_plan=qplan,
        intent=intent_pred,
        top_passages=top_passages,
        amendment_notes=amendment_notes,
        grounded=validated,
        total_latency_ms=round(total_ms, 2),
    )

