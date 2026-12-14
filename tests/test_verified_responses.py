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


@pytest.mark.parametrize(
    ("query", "lang", "expected_snippet", "expected_citation"),
    [
        ("Which day bursary portal go open make student start apply?", "Nigerian Pidgin", "1 June 2026", "N01-P01"),
        ("Can I apply on 28 May 2026?", "English", "1 June 2026", "N01-P01"),
        ("Can I still submit my application on 10 June 2026?", "English", "Yes", "N02-P01"),
        ("Can I apply on 15 August 2026?", "English", "No", "N02-P01"),
        ("Can I still apply on 5 June 2027?", "English", "No", "N02-P01"),
        ("Can I apply on 5 June 2025?", "English", "No", "N01-P01"),
        ("Can I apply on 31 June 2026?", "English", "No", "N02-P01"),
        ("I am a 600-level full-time student with 3.50 CGPA and no scholarship. Am I eligible?", "English", "No", "N03-P01"),
        ("I am a 300-level Engineering student with 2.50 CGPA and NGN 250000 external scholarship. Am I eligible?", "English", "No", "N03-P02"),
        ("Can I receive my bursary into my brother's commercial bank account?", "English", "No", "N05-P01"),
        ("I fit use my guy bank account collect di bursary alert?", "Nigerian Pidgin", "No", "N05-P01"),
        ("I be orphan student, which extra paper I gats add join di normal documents?", "Nigerian Pidgin", "Affidavit", "N06-P01"),
        ("Fresher wey dey 100 level Engineering fit apply?", "Nigerian Pidgin", "No", "N03-P01"),
        ("If I get 250,000 naira external scholarship, I fit still collect ZIT bursary?", "Nigerian Pidgin", "No", "N03-P02"),
    ],
)
def test_real_world_edge_cases_in_english_and_pidgin(
    query: str,
    lang: str,
    expected_snippet: str,
    expected_citation: str,
):
    resp = answer_question(query, reply_language=lang, response_mode="verified")
    assert resp.grounded.answer.strip() != ""
    assert resp.grounded.citation_warnings == []
    assert expected_snippet.lower() in resp.grounded.answer.lower()
    assert expected_citation in resp.grounded.cited_passage_ids
    assert resp.grounded.missing_information == "None"


@pytest.mark.parametrize(
    ("query", "lang", "expected_snippet", "expected_citation"),
    [
        ("What is the deadline?", "English", "10 June 2026", "N02-P01"),
        ("Tell me the deadlines", "English", "10 June 2026", "N02-P01"),
        ("When is the closing date for applying?", "English", "10 June 2026", "N02-P01"),
        ("Until when can I submit my form?", "English", "10 June 2026", "N02-P01"),
        ("When does the bursary open and close?", "English", "10 June 2026", "N02-P01"),
        ("What is the deadline for confirming bank details?", "English", "25 June 2026", "N05-P02"),
        ("List all papers needed to apply", "English", "Tuition Fee Receipt", "N01-P02"),
        ("When will I receive my money?", "English", "21 working days", "N05-P02"),
        ("Why would an application be rejected?", "English", "disqualified", "N08-P01"),
        ("What happens if I lost my ID card?", "English", "3,000", "N09-R03"),
    ],
)
def test_natural_user_queries_do_not_falsely_abstain(
    query: str,
    lang: str,
    expected_snippet: str,
    expected_citation: str,
):
    resp = answer_question(query, reply_language=lang, response_mode="verified")
    assert expected_snippet.lower() in resp.grounded.answer.lower()
    assert expected_citation in resp.grounded.cited_passage_ids
    assert resp.grounded.missing_information == "None"


@pytest.mark.parametrize(
    ("query", "lang", "expected_snippet", "expected_citation"),
    [
        ("Who qualifies to get this bursary?", "English", "200-level", "N03-P01"),
        ("I am in computer science with a 2.3 GPA, can I apply?", "English", "Yes", "N04-P01"),
        ("How can I fix or change a wrong document after I already submitted?", "English", "1,500", "N09-R04"),
        ("How long will it take before they transfer the money to my account?", "English", "21 working days", "N05-P02"),
        ("Do students have to pay any registration charge to apply?", "English", "Free", "N09-R01"),
        ("Where is the office address and what time do they open for document checks?", "English", "Room 14", "N07-P01"),
        ("What happens if I owe library fines or damaged hostel items?", "English", "Library", "N08-P01"),
        ("My parents are deceased and our family has financial hardship, what extra paper do I need?", "English", "Affidavit", "N06-P01"),
        ("How much money do they give for textbooks and lab equipment?", "English", "45,000", "N09-R06"),
        ("Is the tuition relief grant given as cash in hand?", "English", "150,000", "N09-R05"),
        ("How much is the fast 48-hour grade check and is normal check free?", "English", "2,500", "N09-R02"),
        ("Can I use my auntie bank account or family account to receive payment?", "English", "No", "N05-P01"),
        ("If I make mistake for paper wey I upload, how I fit change am?", "Nigerian Pidgin", "1,500", "N09-R04"),
        ("How long e dey take before alert enter bank?", "Nigerian Pidgin", "21 working days", "N05-P02"),
        ("I gats pay anything make I apply?", "Nigerian Pidgin", "Free", "N09-R01"),
        ("Where di office dey and which time dem dey open?", "Nigerian Pidgin", "Room 14", "N07-P01"),
        ("I owe library fine, e fit stop my bursary?", "Nigerian Pidgin", "Library", "N08-P01"),
        ("My papa don die and we no get money, which paper I go add?", "Nigerian Pidgin", "Affidavit", "N06-P01"),
        ("How much be money for textbook and lab equipment?", "Nigerian Pidgin", "45,000", "N09-R06"),
    ],
)
def test_natural_paraphrases_answer_in_english_and_pidgin(
    query: str,
    lang: str,
    expected_snippet: str,
    expected_citation: str,
):
    resp = answer_question(query, reply_language=lang, response_mode="verified")
    assert expected_snippet.lower() in resp.grounded.answer.lower()
    assert expected_citation in resp.grounded.cited_passage_ids
    assert resp.grounded.missing_information == "None"
    assert resp.grounded.citation_warnings == []


@pytest.mark.parametrize(
    "query",
    [
        "How can a student submit a late appeal if they missed the closing date?",
        "Can an approved student defer their grant to next year?",
        "Is there a travel or visa allowance for exchange students?",
        "Does the bursary cover hospital or medical insurance bills?",
        "What is the capital city of Nigeria?",
    ],
)
def test_out_of_scope_queries_abstain_cleanly(query: str):
    resp = answer_question(query, reply_language="English", response_mode="verified")
    assert resp.grounded.cited_passage_ids == []
    assert resp.grounded.next_steps == []
    assert resp.grounded.missing_information != "None"
