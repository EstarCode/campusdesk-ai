"""Tests for deterministic amendment resolution and post-generation citation validation."""

from src.amendments.resolver import extract_supersession_map, resolve_amendments
from src.config import PASSAGES_PATH
from src.document_processing.chunker import load_passages
from src.grounding.citation_validator import validate_and_clean_citations
from src.schemas import GroundedAnswer, RetrievedPassage


def test_amendment_resolver_detects_n02_and_n04():
    passages = {p.passage_id: p for p in load_passages(PASSAGES_PATH)}
    retrieved = [
        RetrievedPassage(passage=passages["N01-P02"], score=0.9, dense_score=0.9, lexical_score=0.9, intent_bonus=0.0, rank=1),
        RetrievedPassage(passage=passages["N02-P01"], score=0.88, dense_score=0.88, lexical_score=0.88, intent_bonus=0.08, rank=2),
        RetrievedPassage(passage=passages["N04-P01"], score=0.70, dense_score=0.7, lexical_score=0.7, intent_bonus=0.0, rank=3),
    ]
    notes = resolve_amendments(retrieved)
    assert len(notes) == 2
    assert any("N02-P01" in n and "N01" in n for n in notes)
    assert any("N04-P01" in n and "N03" in n for n in notes)


def test_supersession_map_tracks_base_notices():
    passages = load_passages(PASSAGES_PATH)
    smap = extract_supersession_map(passages)
    assert "N01" in smap and smap["N01"][0]["amending_doc_id"] == "N02"
    assert "N03" in smap and smap["N03"][0]["amending_doc_id"] == "N04"


def test_citation_validator_filters_hallucinated_ids_and_ungrounded_steps():
    passages = {p.passage_id: p for p in load_passages(PASSAGES_PATH)}
    top3 = [
        RetrievedPassage(passage=passages["N02-P01"], score=0.9, dense_score=0.9, lexical_score=0.9, intent_bonus=0.0, rank=1),
    ]
    ans = GroundedAnswer(
        answer="Application closed on 10 June [N02-P01] and see fake [N99-P01].",
        next_steps=["Do X"],
        missing_information="None",
        cited_passage_ids=["N99-P01"],
        reply_language="English",
    )
    cleaned = validate_and_clean_citations(ans, top3)
    assert cleaned.cited_passage_ids == ["N02-P01"]
    assert len(cleaned.citation_warnings) >= 1

    unknown_ans = GroundedAnswer(
        answer="The notices do not say anything about hostel refunds.",
        next_steps=["Contact hostel"],
        missing_information="No hostel refund policy exists in notices.",
        cited_passage_ids=[],
        reply_language="English",
    )
    cleaned_unknown = validate_and_clean_citations(unknown_ans, top3)
    assert cleaned_unknown.next_steps == []

