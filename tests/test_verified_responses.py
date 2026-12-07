"""Tests for verified bilingual responses, amendment scoping, and unknown handling."""

import pytest

from src.config import PASSAGES_PATH
from src.document_processing.chunker import load_passages
from src.generation.answer_generator import (
    VerifiedResponseGenerator,
    extract_passage_ids,
    resolve_response_mode,
)
from src.pipeline.orchestrator import answer_question
from src.schemas import RetrievedPassage


def _retrieved(passage, rank: int) -> RetrievedPassage:
    return RetrievedPassage(
        passage=passage,
        score=0.9 - (rank * 0.01),
        dense_score=0.8,
        lexical_score=0.8,
        intent_bonus=0.0,
        rank=rank,
    )


def test_verified_response_is_extractive_and_flags_an_uncovered_clause():
    passages = {p.passage_id: p for p in load_passages(PASSAGES_PATH)}
    top_passages = [_retrieved(passages["N02-P01"], 1), _retrieved(passages["N01-P01"], 2)]

    response = VerifiedResponseGenerator().generate(
        query="What is the final application closing date, and how can a student submit a late appeal?",
        reply_language="English",
        top_passages=top_passages,
        amendment_notes=[],
        subqueries=[
            "What is the final application closing date, and how can a student submit a late appeal?",
            "What is the final application closing date",
            "how can a student submit a late appeal",
        ],
    )

    assert "10 June 2026" in response.answer
    assert "[N02-P01]" in response.answer
    assert "[N01-P01]" not in response.answer
    assert response.cited_passage_ids == ["N02-P01"]
    assert "late appeal" in response.missing_information.lower()


def test_worked_acceptance_keeps_unamended_documents_and_resolves_date_in_pidgin():
    resp = answer_question(
        "I fit still apply on 12 June 2026? Which paper I need carry?",
        reply_language="Nigerian Pidgin",
        response_mode="verified",
    )
    assert "No." in resp.grounded.answer
    assert "10 June 2026" in resp.grounded.answer
    assert "N02-P01" in resp.grounded.cited_passage_ids
    assert "N01-P02" in resp.grounded.cited_passage_ids
    assert resp.grounded.missing_information == "None"
    assert len(resp.grounded.next_steps) >= 1


def test_unanswerable_query_abstains_with_zero_citations_and_steps():
    resp = answer_question(
        "Does the bursary office refund hostel accommodation fees during industrial training?",
        reply_language="English",
        response_mode="verified",
    )
    assert resp.grounded.cited_passage_ids == []
    assert resp.grounded.next_steps == []
    assert "hostel" in resp.grounded.missing_information.lower()


def test_citation_id_extraction_handles_plain_model_headers():
    ids = extract_passage_ids("Cited Passage IDs: N01-P02, N02-P01. See [N01-P02].")
    assert ids == ["N01-P02", "N02-P01"]


def test_response_mode_validation_is_explicit():
    assert resolve_response_mode("verified") == "verified"
    assert resolve_response_mode("llm") == "llm"
    with pytest.raises(ValueError, match="Unknown response mode"):
        resolve_response_mode("unsafe")
