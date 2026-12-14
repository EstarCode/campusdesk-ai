import time
from typing import Optional

from src.amendments.resolver import resolve_amendments
from src.classification.classifier import get_classifier
from src.config import (
    DEFAULT_DEPLOYED_CLASSIFIER,
    INTENT_LABELS,
    TOP_K_PASSAGES,
    TRANSLATION_LANGUAGE_CHOICES,
    get_hf_token,
)
from src.generation.answer_generator import HFInferenceGenerator, get_generator
from src.generation.hf_client import translate_text_hf
from src.grounding.citation_validator import validate_and_clean_citations
from src.pipeline.conversation import (
    build_conversational_answer,
    detect_conversational_turn,
    strip_conversational_prefix,
)
from src.pipeline.query_planner import plan_query
from src.retrieval.retriever import get_retriever
from src.schemas import AssistantResponse, GroundedAnswer, IntentPrediction, ReplyLanguage


def _localize_grounded_answer(
    grounded: GroundedAnswer,
    target_language: ReplyLanguage,
) -> GroundedAnswer:
    if target_language not in TRANSLATION_LANGUAGE_CHOICES or not get_hf_token():
        return grounded
    translated_ans = translate_text_hf(grounded.answer, target_language, preserve_citations=True)
    if not translated_ans:
        return grounded
    translated_steps = []
    for step in grounded.next_steps:
        t_step = translate_text_hf(step, target_language, preserve_citations=True)
        translated_steps.append(t_step or step)
    translated_missing = grounded.missing_information
    if grounded.missing_information and grounded.missing_information.lower() != "none":
        t_miss = translate_text_hf(grounded.missing_information, target_language, preserve_citations=False)
        if t_miss:
            translated_missing = t_miss
    return grounded.model_copy(
        update={
            "answer": translated_ans,
            "next_steps": translated_steps,
            "missing_information": translated_missing,
            "reply_language": target_language,
        }
    )


def answer_question(
    query: str,
    reply_language: ReplyLanguage = "English",
    classifier_choice: str = DEFAULT_DEPLOYED_CLASSIFIER,
    generator_model_id: Optional[str] = None,
    response_mode: Optional[str] = None,
    use_subquery_fusion: bool = True,
    intent_bonus_weight: float = 0.08,
) -> AssistantResponse:
    total_start = time.perf_counter()

    orig_plan = plan_query(query, use_subquery_fusion=use_subquery_fusion)
    conv_type = detect_conversational_turn(orig_plan.original_query)
    if conv_type is not None:
        conv_grounded = build_conversational_answer(conv_type, reply_language)
        conv_intent = IntentPrediction(
            label="deadlines",
            confidence=1.0,
            probabilities={label: round(1.0 / len(INTENT_LABELS), 4) for label in INTENT_LABELS},
            model_used="Conversational router",
            latency_ms=0.0,
        )
        total_ms = (time.perf_counter() - total_start) * 1000.0
        return AssistantResponse(
            query=orig_plan.original_query,
            reply_language=reply_language,
            query_plan=orig_plan,
            intent=conv_intent,
            top_passages=[],
            amendment_notes=[],
            grounded=conv_grounded,
            total_latency_ms=round(total_ms, 2),
        )

    is_extra_lang = reply_language in TRANSLATION_LANGUAGE_CHOICES
    has_token = bool(get_hf_token())

    stripped_query = strip_conversational_prefix(orig_plan.original_query)
    working_query = stripped_query or orig_plan.original_query
    if is_extra_lang and has_token:
        translated_q = translate_text_hf(working_query, "English", preserve_citations=False)
        if translated_q:
            working_query = translated_q

    retrieval_plan = (
        orig_plan
        if working_query == orig_plan.original_query
        else plan_query(working_query, use_subquery_fusion=use_subquery_fusion)
    )

    classifier = get_classifier(classifier_choice)
    intent_pred = classifier.predict(retrieval_plan.original_query)

    retriever = get_retriever()
    top_passages = retriever.retrieve(
        subqueries=retrieval_plan.subqueries,
        predicted_intent=intent_pred.label,
        top_k=TOP_K_PASSAGES,
        intent_bonus_weight=intent_bonus_weight,
        intent_confidence=intent_pred.confidence,
    )

    amendment_notes = resolve_amendments(top_passages)

    generator = get_generator(generator_model_id, response_mode=response_mode)
    gen_lang: ReplyLanguage = (
        reply_language
        if (isinstance(generator, HFInferenceGenerator) and has_token)
        else ("Nigerian Pidgin" if reply_language == "Nigerian Pidgin" else "English")
    )
    raw_grounded = generator.generate(
        query=retrieval_plan.original_query,
        reply_language=gen_lang,
        top_passages=top_passages,
        amendment_notes=amendment_notes,
        subqueries=retrieval_plan.subqueries,
    )
    if is_extra_lang and has_token and raw_grounded.raw_model_output == raw_grounded.answer:
        raw_grounded = _localize_grounded_answer(raw_grounded, reply_language)
    elif is_extra_lang and raw_grounded.reply_language != reply_language:
        raw_grounded = raw_grounded.model_copy(update={"reply_language": reply_language})

    validated = validate_and_clean_citations(raw_grounded, top_passages)

    total_ms = (time.perf_counter() - total_start) * 1000.0
    return AssistantResponse(
        query=orig_plan.original_query,
        reply_language=reply_language,
        query_plan=orig_plan,
        intent=intent_pred,
        top_passages=top_passages,
        amendment_notes=amendment_notes,
        grounded=validated,
        total_latency_ms=round(total_ms, 2),
    )
