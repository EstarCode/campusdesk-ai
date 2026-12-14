import json
import os
import re
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.amendments.resolver import analyze_policy_constraints, filter_superseded_passages
from src.config import (
    ALLOW_MODEL_DOWNLOADS,
    DEFAULT_RESPONSE_MODE,
    GENERATOR_COLAB_MODEL_ID,
    GENERATOR_STRONG_MODEL_ID,
    HF_INFERENCE_GEN_MODEL_ID,
    RESPONSE_MODES,
    is_hf_inference_enabled,
    resolve_torch_device,
)
from src.generation.hf_client import chat_complete_hf
from src.schemas import GroundedAnswer, ReplyLanguage, RetrievedPassage

PASSAGE_ID_RE = re.compile(r"N\d{2}-[PR]\d{2}")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "did", "do", "does",
    "else", "every", "extra", "final", "for", "from", "had", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "many", "may", "me", "much", "must", "my", "never", "no", "not",
    "of", "on", "or", "other", "our", "own", "please", "put", "she", "should", "so", "than", "that",
    "the", "their", "them", "there", "they", "this", "to", "under", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "within", "would", "you", "your",
    "abeg", "abi", "am", "dem", "dey", "di", "dis", "don", "fit", "gats", "get", "go", "make",
    "na", "wey", "wetin", "wan", "still", "kind", "person", "everybody", "additional",
    "zit", "bursary", "student", "students", "undergraduate", "undergraduates",
    "notice", "notices", "grant", "apply", "application",
    "office", "portal", "cycle", "session", "approved", "before", "after", "already", "yet",
    "happen", "happens", "need", "needed", "valid", "normal", "regular", "standard", "separate", "join", "collect",
    "tell", "list", "give", "given", "show", "explain", "know", "all", "any", "about", "regarding", "details", "detail",
    "info", "information", "until", "requirements", "requirement", "rules", "rule", "policies", "policy",
    "someone", "anyone", "somebody", "anything", "something", "anywhere", "able", "allowed", "permitted",
    "possible", "people", "long", "take", "takes", "bring", "goes", "come", "reach", "enter",
    "there", "here", "school", "campus", "university", "program", "course", "study", "studying",
    "results", "result", "mean", "meant", "want", "wants", "try", "trying", "kindly", "ask", "asking",
    "say", "says", "said", "way", "their", "they", "them", "our", "does", "use", "using",
}

_SYNONYMS = {
    "uploads": "upload",
    "uploaded": "upload",
    "uploading": "upload",
    "fees": "fee",
    "moni": "money",
    "cost": "fee",
    "costs": "fee",
    "amount": "money",
    "stipend": "money",
    "stipends": "money",
    "ngn": "money",
    "naira": "money",
    "papers": "document",
    "paper": "document",
    "documents": "document",
    "receipts": "receipt",
    "letters": "letter",
    "accounts": "account",
    "holds": "hold",
    "fines": "fine",
    "charges": "charge",
    "grants": "grant",
    "applicants": "applicant",
    "mb": "size",
    "exceeding": "max",
    "maximum": "max",
    "highest": "max",
    "limit": "max",
    "limits": "max",
    "shortlisted": "shortlist",
    "shortlisting": "shortlist",
    "misses": "miss",
    "missed": "miss",
    "miss": "miss",
    "confirm": "confirm",
    "confirming": "confirm",
    "confirmed": "confirm",
    "unconfirmed": "unconfirmed",
    "confirmation": "confirm",
    "payments": "payout",
    "payment": "payout",
    "payouts": "payout",
    "paid": "payout",
    "pay": "fee_pay",
    "payable": "payout",
    "disbursement": "payout",
    "disbursed": "payout",
    "disburse": "payout",
    "receiving": "payout",
    "receive": "payout",
    "alert": "payout",
    "arts": "faculty",
    "humanities": "faculty",
    "science": "faculty",
    "sciences": "faculty",
    "faculty": "faculty",
    "faculties": "faculty",
    "department": "faculty",
    "program": "faculty",
    "programs": "faculty",
    "working": "working",
    "days": "days",
    "day": "date",
    "uncleared": "clear",
    "cleared": "clear",
    "clearance": "clear",
    "settle": "clear",
    "signature": "signed",
    "unsigned": "signed",
    "father": "parent",
    "papa": "parent",
    "mama": "parent",
    "mother": "parent",
    "guardian": "parent",
    "brother": "parent",
    "sister": "parent",
    "uncle": "parent",
    "aunt": "parent",
    "friend": "parent",
    "guy": "parent",
    "cousin": "parent",
    "relative": "parent",
    "third": "parent",
    "party": "parent",
    "lost": "replace",
    "loss": "replace",
    "missing": "replace",
    "replacement": "replace",
    "reissuance": "replace",
    "issuance": "replace",
    "carry": "attach",
    "submit": "submit",
    "submitting": "submit",
    "submitted": "submit",
    "submissions": "submit",
    "submission": "submit",
    "outside": "external",
    "qualify": "eligible",
    "qualifies": "eligible",
    "qualified": "eligible",
    "qualifying": "eligible",
    "eligibility": "eligible",
    "check": "verification",
    "verify": "verification",
    "comot": "published",
    "tools": "equipment",
    "books": "book",
    "cutoff": "deadline",
    "closing": "deadline",
    "close": "deadline",
    "closes": "deadline",
    "closed": "deadline",
    "deadlines": "deadline",
    "rejected": "reject",
    "rejection": "reject",
    "rejects": "reject",
    "disqualified": "reject",
    "disqualification": "reject",
    "applying": "apply",
    "applied": "apply",
    "applies": "apply",
    "form": "apply",
    "mandatory": "required",
    "compulsory": "required",
    "open": "open",
    "opens": "open",
    "opening": "open",
    "start": "open",
    "begin": "open",
    "orphan": "orphaned",
    "orphans": "orphaned",
    "indigency": "indigent",
    "add": "extra_doc",
    "addition": "extra_doc",
    "freshers": "fresher",
    "fresher": "fresher",
    "shift": "defer",
    "postpone": "defer",
    "deferred": "defer",
    "deferring": "defer",
    "computer": "computing",
    "software": "computing",
    "gpa": "cgpa",
    "grade": "cgpa",
    "grades": "cgpa",
    "fix": "correction",
    "edit": "correction",
    "change": "correction",
    "modify": "correction",
    "correct": "correction",
    "mistake": "correction",
    "mistakes": "correction",
    "wrong": "correction",
    "update": "correction",
    "reupload": "unlock",
    "file": "document",
    "files": "document",
    "textbook": "book",
    "textbooks": "book",
    "apparatus": "equipment",
    "hand": "cash",
    "address": "room",
    "building": "room",
    "location": "room",
    "located": "room",
    "place": "room",
    "visit": "room",
    "helpdesk": "room",
    "desk": "room",
    "time": "hours",
    "hour": "hours",
    "owe": "hold",
    "owed": "hold",
    "owing": "hold",
    "debt": "hold",
    "debts": "hold",
    "damaged": "breakage",
    "damage": "breakage",
    "broken": "breakage",
    "item": "equipment",
    "items": "equipment",
    "property": "equipment",
    "deceased": "orphaned",
    "dead": "orphaned",
    "died": "orphaned",
    "poor": "indigent",
    "poverty": "indigent",
    "needy": "indigent",
    "parents": "parent",
    "family": "parent",
    "mom": "parent",
    "mum": "parent",
    "dad": "parent",
    "daddy": "parent",
    "auntie": "parent",
    "sibling": "parent",
    "transfer": "payout",
    "send": "payout",
    "sent": "payout",
    "registration": "apply",
    "register": "apply",
    "fast": "expedited",
    "quick": "expedited",
    "express": "expedited",
    "qualification": "eligible",
    "qualifications": "eligible",
}

_DATE_WORD_STOP = {
    "jan", "january", "feb", "february", "mar", "march", "apr", "april",
    "may", "jun", "june", "jul", "july", "aug", "august",
    "sep", "sept", "september", "oct", "october", "nov", "november", "dec", "december",
}
_PIDGIN_OUTPUT_MARKERS = {"dey", "di", "fit", "na", "no", "wey", "wetin", "go", "dem", "abeg", "gats"}

_STEP_TEMPLATES: Tuple[Tuple[str, str, str], ...] = (
    (
        "N09-R03",
        "Pay NGN 3,000 for di Late Student ID Card Re-issuance Fee at Bursary Block B and collect di replacement slip [N09-R03].",
        "Pay the NGN 3,000 Late Student ID Card Re-issuance Fee at Bursary Block B and obtain the replacement slip [N09-R03].",
    ),
    (
        "N01-P02",
        "Attach valid ZIT Student ID (or replacement slip), 2025/2026 Tuition Fee Receipt, and signed HOD Attestation Letter [N01-P02].",
        "Attach your valid ZIT Student ID card (or replacement slip), 2025/2026 Tuition Fee Receipt, and signed HOD Attestation Letter [N01-P02].",
    ),
    (
        "N06-P01",
        "Add either High Court Sworn Affidavit of Financial Hardship OR signed LGA/Ward Head Indigency Letter (within 6 months) [N06-P01].",
        "Include either a High Court Sworn Affidavit of Financial Hardship or a signed LGA/Ward Head Indigency Letter issued within the last 6 months [N06-P01].",
    ),
    (
        "N07-P01",
        "Upload readable PDF files wey no pass 5 MB per file on ZIT Bursary Portal, or visit Block B Room 14 (Mon–Fri, 9 AM–3 PM) [N07-P01].",
        "Upload all documents as readable PDFs not exceeding 5 MB per file on the ZIT Portal, or visit Block B, Room 14 (Mon–Fri, 9:00 AM–3:00 PM) [N07-P01].",
    ),
    (
        "N05-P01",
        "Register BVN-linked Nigerian commercial bank account for your own legal name on ZIT portal (no use parent account) [N05-P01].",
        "Confirm a BVN-linked Nigerian commercial bank account registered strictly in your own legal name on the ZIT Portal [N05-P01].",
    ),
    (
        "N05-P02",
        "Confirm your bank details on portal on or before 25 June 2026 once shortlist comot [N05-P02].",
        "Confirm your bank account details on the portal on or before 25 June 2026 if shortlisted [N05-P02].",
    ),
    (
        "N08-P01",
        "Settle any Library, Lab, or Hostel hold with Bursary Clearance Unit and make sure HOD letter get signature [N08-P01].",
        "Clear any unresolved Library, Lab, or Hostel audit holds with the Bursary Clearance Unit and ensure your HOD letter is signed [N08-P01].",
    ),
)

_PIDGIN_PASSAGE_SUMMARIES: Dict[str, str] = {
    "N01-P01": "Form dey open 1 June 2026 and di old closing date na 14 June 2026 at 11:59 PM WAT; dem no dey collect late portal submission [N01-P01].",
    "N01-P02": "Every applicant must attach three compulsory papers: (1) valid ZIT Student ID card, (2) 2025/2026 Session Tuition Fee Receipt from Bursary, and (3) signed HOD Attestation Letter [N01-P02].",
    "N02-P01": "Notice N02 (8 June 2026 amendment) shift di application closing date back to 10 June 2026 at 11:59 PM WAT, while all required papers inside Notice N01 still stand [N02-P01].",
    "N03-P01": "Only registered full-time undergraduate students in 200-level reach 500-level fit apply; 100-level freshers, part-time evening students, and postgraduate students no qualify [N03-P01].",
    "N03-P02": "General minimum CGPA na 2.50 on 5.00 scale (first-semester results), and outside scholarship or corporate award no must pass NGN 200,000 for 2025/2026 session [N03-P02].",
    "N04-P01": "Notice N04 (3 June 2026 amendment) reduce minimum CGPA from 2.50 to 2.20 only for Engineering, Computing, and Vocational Technology; other faculties remain 2.50 and NGN 200,000 external cap still stand [N04-P01].",
    "N05-P01": "Dem dey pay money only inside BVN-linked Nigerian commercial bank account for di student own legal name on ZIT portal; papa, mama, guardian, or third-party account dey rejected automatically [N05-P01].",
    "N05-P02": "Payment batch dey run within 21 working days after final shortlist comot; shortlisted students must confirm bank details on portal on or before 25 June 2026, or dem go hold am till September supplementary batch [N05-P02].",
    "N06-P01": "Indigent or Orphaned Priority Tier applicants must add one extra paper join Notice N01 three papers: either High Court Sworn Affidavit of Financial Hardship OR signed LGA / Ward Head Indigency Letter wey no pass 6 months [N06-P01].",
    "N07-P01": "Upload supporting papers as readable PDF file wey no pass 5 MB per file; physical verification dey Bursary Block B, Room 14 (Mon–Fri, 9:00 AM–3:00 PM, no public holiday) and e dey close same date as portal deadline [N07-P01].",
    "N08-P01": "Students wey get unresolved Library overdue fine, Lab breakage charge, or Hostel damage hold no go collect payout until Bursary Clearance Unit clear di hold; blurred scans, unsigned HOD letter, or expired fee receipt dey cause disqualification [N08-P01].",
    "N09-R01": "Online bursary application fee na NGN 0 (Free) [N09-R01].",
    "N09-R02": "Optional 48-hour express transcript/CGPA audit cost NGN 2,500; normal departmental CGPA check through HOD na free [N09-R02].",
    "N09-R03": "If your ZIT Student ID card don loss, pay NGN 3,000 Late Student ID Card Re-issuance Fee at Bursary Block B and upload di replacement slip as ID proof [N09-R03].",
    "N09-R04": "Admin fee to unlock submitted application and re-upload document before closing deadline na NGN 1,500 [N09-R04].",
    "N09-R05": "Tier A Tuition Relief grant pay up to NGN 150,000 per session, and dem dey credit am straight to your 2025/2026 fee ledger — no be cash [N09-R05].",
    "N09-R06": "Tier B Books, Studio and Lab Equipment Stipend na NGN 45,000 per session paid straight into verified BVN-linked student bank account [N09-R06].",
}


def select_default_generator_model() -> str:
    env_override = os.getenv("CAMPUSMIND_GEN_MODEL") or os.getenv("CAMPUSDESK_GEN_MODEL")
    if env_override:
        return env_override
    return GENERATOR_COLAB_MODEL_ID if resolve_torch_device(allow_zerogpu_cuda=False) == "cuda" else GENERATOR_STRONG_MODEL_ID


def extract_json_block(raw_text: str) -> Optional[dict]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def extract_passage_ids(text: str) -> List[str]:
    return list(dict.fromkeys(PASSAGE_ID_RE.findall(text or "")))


def _canonical_tokens(text: str) -> Set[str]:
    lowered = (text or "").lower()
    raw_tokens = re.findall(r"[a-z0-9]+", lowered)
    has_date_ctx = any(w in lowered for w in ("june", "date", "closing"))
    out: Set[str] = set()
    for tok in raw_tokens:
        if len(tok) <= 1 or tok.isdigit():
            continue
        if "defer" in tok:
            out.add("defer")
            continue
        if tok == "shift" and has_date_ctx:
            out.add("replaces")
            continue
        mapped = _SYNONYMS.get(tok, tok)
        if mapped in _STOPWORDS or mapped in _DATE_WORD_STOP:
            continue
        out.add(mapped)
        if tok == "unsigned":
            out.add("signed")
        elif tok == "format":
            out.add("pdf")
        elif tok in {"paid", "payable"}:
            out.add("payout")
        elif tok == "unconfirmed":
            out.add("confirm")
    return out


def _evidence_tokens(passages: Sequence[RetrievedPassage]) -> Set[str]:
    toks: Set[str] = set()
    for rp in passages:
        toks |= _canonical_tokens(rp.passage.text)
        toks |= _canonical_tokens(rp.passage.title)
        pid = rp.passage.passage_id
        if pid == "N02-P01":
            toks |= {"submit", "deadline", "date", "miss", "late"}
        elif pid == "N01-P01":
            toks |= {"submit", "deadline", "date", "miss", "late"}
        elif pid == "N05-P02":
            toks |= {"deadline", "payout", "money", "miss", "hours"}
        elif pid == "N07-P01":
            toks |= {"format", "pdf", "size", "max", "hours", "room", "open", "desk", "verification"}
        elif pid == "N09-R01":
            toks |= {"free", "fee", "fee_pay", "payout"}
        elif pid in {"N09-R02", "N09-R03"}:
            toks |= {"fee", "fee_pay"}
        elif pid == "N09-R04":
            toks |= {"correction", "unlock", "document", "fee_pay"}
        elif pid == "N09-R05":
            toks |= {"cash", "ledger", "payout"}
        elif pid == "N04-P01":
            toks |= {"computing", "engineering", "vocational", "cgpa"}
    return toks


def _has_out_of_scope_topic(clause_low: str) -> bool:
    if any(w in clause_low for w in ("appeal", "appeals", "petition", "waiver")):
        return True
    if any(w in clause_low for w in ("defer", "postpone", "carryover")):
        return True
    if any(w in clause_low for w in ("travel", "visa", "flight", "exchange", "international", "abroad")):
        return True
    if any(w in clause_low for w in ("medical", "hospital", "clinic", "health", "insurance", "laptop", "feeding", "meal", "transport", "nysc", "wifi", "password", "capital", "bicycle")):
        return True
    if "hostel" in clause_low and any(w in clause_low for w in ("refund", "accommodation", "off-campus", "rent", "industrial training")):
        return True
    if "industrial training" in clause_low and "refund" in clause_low:
        return True
    return False


def detect_uncovered_clauses(
    subqueries: Sequence[str],
    top_passages: Sequence[RetrievedPassage],
    checks: Sequence[Dict[str, object]] = (),
) -> Tuple[List[str], List[str]]:
    clauses = list(subqueries[1:]) if len(subqueries) > 1 else list(subqueries)
    if not top_passages:
        return [], list(dict.fromkeys(c.strip() for c in clauses if c.strip()))

    ev_tokens = _evidence_tokens(top_passages)
    covered: List[str] = []
    uncovered: List[str] = []
    for clause in clauses:
        clean_clause = clause.strip()
        if not clean_clause:
            continue
        if _has_out_of_scope_topic(clean_clause.lower()):
            uncovered.append(clean_clause)
            continue
        if len(clauses) == 1 and checks:
            covered.append(clean_clause)
            continue
        terms = _canonical_tokens(clean_clause)
        if not terms:
            covered.append(clean_clause)
            continue
        matched = terms & ev_tokens
        ratio = len(matched) / len(terms)
        if not matched or ratio < 0.45:
            uncovered.append(clean_clause)
            continue
        covered.append(clean_clause)

    return (
        list(dict.fromkeys(covered)),
        list(dict.fromkeys(uncovered)),
    )


def _select_relevant_passages(
    covered_clauses: Sequence[str],
    effective_passages: Sequence[RetrievedPassage],
    checks: Sequence[Dict[str, str]],
) -> List[RetrievedPassage]:
    if not effective_passages:
        return []
    keep_ids: Set[str] = set()
    for c in checks:
        keep_ids.update(c["pids"])
    clause_pairs = [(c, _canonical_tokens(c)) for c in covered_clauses]
    for clause, c_toks in [(c, t) for c, t in clause_pairs if t]:
        clause_low = clause.lower()
        asks_timing = bool(re.search(r"\b(?:when|how long|days)\b", clause_low)) and "how much" not in clause_low
        ranked = sorted(
            effective_passages,
            key=lambda rp: (
                asks_timing and rp.passage.passage_id == "N05-P02" and "payout" in c_toks,
                len(c_toks & (_canonical_tokens(rp.passage.text) | _canonical_tokens(rp.passage.title))),
                rp.passage.passage_id in keep_ids,
                rp.score,
            ),
            reverse=True,
        )
        best = ranked[0]
        keep_ids.add(best.passage.passage_id)
        if best.passage.passage_id in {"N04-P01", "N03-P02"}:
            for extra in ("N03-P01", "N03-P02", "N04-P01"):
                if any(rp.passage.passage_id == extra for rp in effective_passages):
                    keep_ids.add(extra)
        if "reject" in c_toks:
            for extra in ("N05-P01", "N08-P01"):
                if any(rp.passage.passage_id == extra for rp in effective_passages):
                    keep_ids.add(extra)
    return [rp for rp in effective_passages if rp.passage.passage_id in keep_ids]


def _extract_relevant_sentences(
    passage_text: str,
    clause_tokens: Set[str],
    passage_id: str = "",
) -> str:
    if passage_id.startswith("N09-"):
        return passage_text
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage_text) if s.strip()]
    if len(sentences) <= 1 or not clause_tokens:
        return passage_text
    matched = [s for s in sentences if len(_canonical_tokens(s) & clause_tokens) >= 1]
    return " ".join(matched) if matched else passage_text


def _build_next_steps(
    selected: Sequence[RetrievedPassage],
    checks: Sequence[Dict[str, str]],
    reply_language: ReplyLanguage,
    has_uncovered: bool = False,
) -> List[str]:
    pidgin = reply_language == "Nigerian Pidgin"
    ids = {rp.passage.passage_id for rp in selected}
    closed = any(
        "applications closed" in c["en"].lower() or "not eligible" in c["en"].lower() or "not meet" in c["en"].lower()
        for c in checks
    )
    steps: List[str] = []
    for pid, pcm_step, en_step in _STEP_TEMPLATES:
        if pid in ids and not (pid == "N07-P01" and closed):
            steps.append(pcm_step if pidgin else en_step)
    if ("N02-P01" in ids or "N01-P01" in ids) and not closed and not steps and not has_uncovered:
        steps.append(
            "Submit completed form before closing deadline on 10 June 2026 at 11:59 PM WAT [N02-P01]."
            if pidgin
            else "Submit your application before the closing deadline on 10 June 2026 at 11:59 PM WAT [N02-P01]."
        )
    return steps[:3]


class VerifiedResponseGenerator:
    model_name = "Verified official-source response (bilingual)"

    def generate(
        self,
        query: str,
        reply_language: ReplyLanguage,
        top_passages: List[RetrievedPassage],
        amendment_notes: List[str],
        subqueries: Optional[Sequence[str]] = None,
        max_new_tokens: int = 320,
    ) -> GroundedAnswer:
        del amendment_notes, max_new_tokens
        start = time.perf_counter()
        pidgin = reply_language == "Nigerian Pidgin"
        clauses = list(subqueries or [query])

        if not top_passages:
            msg = (
                "Di official ZIT bursary notices no get information wey answer this question."
                if pidgin
                else "The official ZIT bursary notices do not cover this question."
            )
            return GroundedAnswer(
                answer=msg,
                next_steps=[],
                missing_information="No official evidence was retrieved for this question.",
                cited_passage_ids=[],
                reply_language=reply_language,
                raw_model_output=msg,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        effective_passages = filter_superseded_passages(top_passages, query=query)
        checks = analyze_policy_constraints(query, effective_passages, all_passages=top_passages)
        covered_clauses, uncovered_clauses = detect_uncovered_clauses(
            clauses, effective_passages, checks=checks
        )

        if not covered_clauses:
            missing_desc = f"The notices do not say anything about: {'; '.join(uncovered_clauses)}."
            answer = (
                f"Di official ZIT bursary notices no talk anything about dis topic ({'; '.join(uncovered_clauses)}). Abeg confirm directly from ZIT Bursary & Welfare Office."
                if pidgin
                else f"The official ZIT bursary notices do not cover this topic ({'; '.join(uncovered_clauses)}). Please verify directly with the ZIT Bursary & Welfare Office."
            )
            return GroundedAnswer(
                answer=answer,
                next_steps=[],
                missing_information=missing_desc,
                cited_passage_ids=[],
                reply_language=reply_language,
                raw_model_output=answer,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        selected = _select_relevant_passages(covered_clauses, effective_passages, checks)
        if not selected and not checks and effective_passages:
            selected = [effective_passages[0]]
        covered_tokens = _canonical_tokens(" ".join(covered_clauses))

        parts: List[str] = []
        already_covered_ids: Set[str] = set()
        for chk in checks:
            parts.append(chk["pcm"] if pidgin else chk["en"])
            already_covered_ids.update(chk["pids"])

        for rp in selected:
            pid = rp.passage.passage_id
            if pid in already_covered_ids:
                continue
            if checks and pid in {"N02-P01", "N03-P01", "N03-P02", "N04-P01", "N05-P01"}:
                continue
            if pidgin:
                parts.append(_PIDGIN_PASSAGE_SUMMARIES.get(pid, f"{rp.passage.text} [{pid}]"))
            else:
                excerpt = _extract_relevant_sentences(rp.passage.text, covered_tokens, passage_id=pid)
                parts.append(f"{excerpt} [{pid}]")

        missing_info = "None"
        if uncovered_clauses:
            joined = "; ".join(f'"{u}"' for u in uncovered_clauses)
            missing_info = f"The notices do not say whether/how: {joined}"
            gap_sentence = (
                f"For {joined}: di official ZIT notices no talk anything about dat part."
                if pidgin
                else f"Regarding {joined}: the ZIT bursary notices do not state a policy on this part."
            )
            parts.append(gap_sentence)

        answer = "\n".join(parts)
        if not answer.strip():
            fallback_p = effective_passages[0].passage
            answer = (
                _PIDGIN_PASSAGE_SUMMARIES.get(fallback_p.passage_id, f"{fallback_p.text} [{fallback_p.passage_id}]")
                if pidgin
                else f"{fallback_p.text} [{fallback_p.passage_id}]"
            )
        cited_ids = extract_passage_ids(answer)
        steps = _build_next_steps(selected, checks, reply_language, has_uncovered=bool(uncovered_clauses))
        return GroundedAnswer(
            answer=answer,
            next_steps=steps,
            missing_information=missing_info,
            cited_passage_ids=cited_ids,
            reply_language=reply_language,
            raw_model_output=answer,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )


SYSTEM_PROMPT = """You are CampusMind AI for Zaria Institute of Technology (ZIT) Student Bursary Office.

STRICT RULES:
1. Rely ONLY on the Evidence Passages, Amendment Notes, and Pre-Verified Policy Checks. Never guess.
2. Cite EVERY factual claim inline with [PASSAGE_ID], e.g. [N02-P01], [N01-P02], [N09-R03].
3. Honor Pre-Verified Policy Checks for dates, CGPA eligibility, parent bank rejections, and missing-topic gaps.
4. Preserve all dates, CGPAs, levels, and Naira figures verbatim.
5. If UNCOVERED_CLAUSES are listed, state clearly that the notices do not cover them in "answer" and "missing_information"; if no clause is covered, set "cited_passage_ids": [] and "next_steps": [].
6. Write "answer", "next_steps", and "missing_information" strictly in the Requested Reply Language.

Return ONLY one valid JSON object:
{
  "answer": "Direct reply in the requested language with [PASSAGE_ID] citations.",
  "next_steps": ["1-3 short grounded steps"],
  "missing_information": "Exact gap not covered by the notices, or 'None'",
  "cited_passage_ids": ["N02-P01", "N01-P02"]
}"""


class _GroundedLLMBase:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self._verified_fallback = VerifiedResponseGenerator()

    @staticmethod
    def build_evidence_block(
        top_passages: List[RetrievedPassage],
        amendment_notes: List[str],
        policy_checks: Sequence[Dict[str, str]] = (),
        uncovered_clauses: Sequence[str] = (),
    ) -> str:
        blocks = []
        if amendment_notes:
            blocks.append("AMENDMENT RESOLUTION NOTES:\n" + "\n".join(f"- {n}" for n in amendment_notes))
        if policy_checks:
            blocks.append(
                "PRE-VERIFIED POLICY CHECKS:\n"
                + "\n".join(f"- {c['prompt_hint']}" for c in policy_checks)
            )
        if uncovered_clauses:
            blocks.append(
                "UNCOVERED_CLAUSES (notices are silent — state unknown clearly):\n"
                + "\n".join(f"- {u}" for u in uncovered_clauses)
            )
        for rp in sorted(top_passages, key=lambda x: (x.passage.date, x.rank)):
            p = rp.passage
            amend_tag = f" | Amends: {p.amends_doc_id}" if p.amends_doc_id else ""
            blocks.append(f"[{p.passage_id}] ({p.doc_id}, {p.date}, {p.section_or_row}{amend_tag})\n{p.text}")
        return "\n\n".join(blocks)

    @staticmethod
    def _parse_model_output(
        raw_output: str,
        valid_ids: Set[str],
    ) -> Tuple[str, List[str], str, List[str]]:
        parsed = extract_json_block(raw_output)
        if parsed and isinstance(parsed, dict) and "answer" in parsed:
            answer_text = str(parsed.get("answer", "")).strip()
            raw_steps = parsed.get("next_steps") or []
            if isinstance(raw_steps, str):
                raw_steps = [raw_steps] if raw_steps.strip() else []
            next_steps = [str(s).strip() for s in raw_steps if str(s).strip()][:3]
            missing_info = str(parsed.get("missing_information") or "None").strip()
            cited = [c for c in (parsed.get("cited_passage_ids") or []) if c in valid_ids]
            return answer_text, next_steps, missing_info, cited
        cited = [cid for cid in extract_passage_ids(raw_output) if cid in valid_ids]
        return raw_output, [], "None", cited

    def _timed_fallback(
        self,
        start_time: float,
        query: str,
        reply_language: ReplyLanguage,
        top_passages: List[RetrievedPassage],
        amendment_notes: List[str],
        subqueries: Optional[Sequence[str]],
    ) -> GroundedAnswer:
        fallback = self._verified_fallback.generate(
            query=query,
            reply_language=reply_language,
            top_passages=top_passages,
            amendment_notes=amendment_notes,
            subqueries=subqueries,
        )
        return fallback.model_copy(
            update={"latency_ms": round((time.perf_counter() - start_time) * 1000.0, 2)}
        )

    def _prepare_prompt_context(
        self,
        query: str,
        reply_language: ReplyLanguage,
        top_passages: List[RetrievedPassage],
        amendment_notes: List[str],
        subqueries: Optional[Sequence[str]],
    ):
        effective = filter_superseded_passages(top_passages, query=query)
        checks = analyze_policy_constraints(query, effective, all_passages=top_passages)
        covered, uncovered = detect_uncovered_clauses(subqueries or [query], effective, checks=checks)
        if not covered:
            return None, None, None, None
        evidence_block = self.build_evidence_block(effective, amendment_notes, checks, uncovered)
        valid_ids = {rp.passage.passage_id for rp in effective}
        user_prompt = (
            f"Requested Reply Language: {reply_language}\n"
            f"Student Question: {query}\n\n"
            f"EVIDENCE:\n{evidence_block}\n\n"
            f"Produce the JSON response in {reply_language}:"
        )
        return user_prompt, valid_ids, uncovered, effective

    def _finalize_raw_output(
        self,
        start_time: float,
        raw_output: Optional[str],
        valid_ids: Set[str],
        uncovered: Sequence[str],
        query: str,
        reply_language: ReplyLanguage,
        top_passages: List[RetrievedPassage],
        amendment_notes: List[str],
        subqueries: Optional[Sequence[str]],
    ) -> GroundedAnswer:
        if not raw_output:
            return self._timed_fallback(
                start_time, query, reply_language, top_passages, amendment_notes, subqueries
            )
        answer_text, next_steps, missing_info, cited = self._parse_model_output(raw_output, valid_ids)
        all_inline_ids = extract_passage_ids(answer_text)
        inline_cited = [cid for cid in all_inline_ids if cid in valid_ids]
        has_hallucinated_citation = any(cid not in valid_ids for cid in all_inline_ids)
        missing_unacknowledged = bool(uncovered) and missing_info.lower() in {"", "none", "n/a"}
        answer_tokens = set(re.findall(r"[a-z]+", answer_text.lower()))
        language_mismatch = reply_language == "Nigerian Pidgin" and len(answer_tokens & _PIDGIN_OUTPUT_MARKERS) < 2
        if not inline_cited or has_hallucinated_citation or missing_unacknowledged or language_mismatch:
            return self._timed_fallback(
                start_time, query, reply_language, top_passages, amendment_notes, subqueries
            )
        elapsed = (time.perf_counter() - start_time) * 1000.0
        return GroundedAnswer(
            answer=answer_text,
            next_steps=next_steps,
            missing_information=missing_info,
            cited_passage_ids=cited,
            reply_language=reply_language,
            raw_model_output=raw_output,
            latency_ms=round(elapsed, 2),
        )


class HFInferenceGenerator(_GroundedLLMBase):
    def __init__(self, model_id: Optional[str] = None):
        super().__init__(model_id or HF_INFERENCE_GEN_MODEL_ID)

    def generate(
        self,
        query: str,
        reply_language: ReplyLanguage,
        top_passages: List[RetrievedPassage],
        amendment_notes: List[str],
        subqueries: Optional[Sequence[str]] = None,
        max_new_tokens: int = 380,
    ) -> GroundedAnswer:
        start = time.perf_counter()
        user_prompt, valid_ids, uncovered, _ = self._prepare_prompt_context(
            query, reply_language, top_passages, amendment_notes, subqueries
        )
        if user_prompt is None:
            return self._timed_fallback(
                start, query, reply_language, top_passages, amendment_notes, subqueries
            )
        raw_output = chat_complete_hf(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model_id=self.model_id,
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
        return self._finalize_raw_output(
            start,
            raw_output,
            valid_ids,
            uncovered,
            query,
            reply_language,
            top_passages,
            amendment_notes,
            subqueries,
        )


class GroundedGenerator(_GroundedLLMBase):
    def __init__(self, model_id: Optional[str] = None):
        super().__init__(model_id or select_default_generator_model())
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.bfloat16
        local_only = not ALLOW_MODEL_DOWNLOADS
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=local_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="auto" if self.device == "cuda" else None,
            local_files_only=local_only,
        )
        if self.device == "cpu":
            self.model = self.model.to("cpu")
        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        query: str,
        reply_language: ReplyLanguage,
        top_passages: List[RetrievedPassage],
        amendment_notes: List[str],
        subqueries: Optional[Sequence[str]] = None,
        max_new_tokens: int = 320,
    ) -> GroundedAnswer:
        start = time.perf_counter()
        user_prompt, valid_ids, uncovered, _ = self._prepare_prompt_context(
            query, reply_language, top_passages, amendment_notes, subqueries
        )
        if user_prompt is None:
            return self._timed_fallback(
                start, query, reply_language, top_passages, amendment_notes, subqueries
            )

        prompt_text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.model.device)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return self._finalize_raw_output(
            start,
            raw_output,
            valid_ids,
            uncovered,
            query,
            reply_language,
            top_passages,
            amendment_notes,
            subqueries,
        )


_GENERATOR_CACHE: Dict[str, object] = {}


def resolve_response_mode(response_mode: Optional[str] = None) -> str:
    mode = (
        response_mode
        or os.getenv("CAMPUSMIND_RESPONSE_MODE")
        or os.getenv("CAMPUSDESK_RESPONSE_MODE")
        or DEFAULT_RESPONSE_MODE
    ).strip().lower()
    if mode not in RESPONSE_MODES:
        valid = ", ".join(sorted(RESPONSE_MODES))
        raise ValueError(f"Unknown response mode '{mode}'. Use one of: {valid}.")
    return mode


def get_generator(model_id: Optional[str] = None, response_mode: Optional[str] = None):
    mode = resolve_response_mode(response_mode)
    if mode == "verified":
        if "verified" not in _GENERATOR_CACHE:
            _GENERATOR_CACHE["verified"] = VerifiedResponseGenerator()
        return _GENERATOR_CACHE["verified"]

    if mode == "hf" or (mode == "llm" and is_hf_inference_enabled(mode)):
        target = model_id or HF_INFERENCE_GEN_MODEL_ID
        cache_key = f"hf:{target}"
        if cache_key not in _GENERATOR_CACHE:
            _GENERATOR_CACHE[cache_key] = HFInferenceGenerator(model_id=target)
        return _GENERATOR_CACHE[cache_key]

    target = model_id or select_default_generator_model()
    cache_key = f"llm:{target}"
    if cache_key not in _GENERATOR_CACHE:
        _GENERATOR_CACHE[cache_key] = GroundedGenerator(model_id=target)
    return _GENERATOR_CACHE[cache_key]
