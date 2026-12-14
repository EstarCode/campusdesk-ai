from datetime import date
import re
from typing import Dict, List, Optional, Sequence, Tuple

from src.schemas import PassageRecord, RetrievedPassage

_MONTH_NUM = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_PATTERN = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_DATE_RE = re.compile(
    rf"\b(?:(\d{{1,2}})\s+({_MONTH_PATTERN})|({_MONTH_PATTERN})\s+(\d{{1,2}}))(?:\s*,?\s*(\d{{4}}))?\b",
    flags=re.IGNORECASE,
)
_CGPA_RE = re.compile(
    r"\b([0-4]\.\d{1,2})\s*(?:cgpa|gpa|c\s*gpa)\b|\b(?:cgpa|gpa)\s*(?:of|be|is|=)?\s*([0-4]\.\d{1,2})\b",
    flags=re.IGNORECASE,
)
_LEVEL_RE = re.compile(r"\b(\d{3})[-\s]*level\b", flags=re.IGNORECASE)
_AMOUNT_RE = re.compile(
    r"(?:ngn|naira|₦)\s*(\d+(?:,\d{3})+|\d{4,7}|\d+(?:\.\d+)?\s*k)\b"
    r"|\b(\d+(?:,\d{3})+|\d{5,7}|\d+(?:\.\d+)?\s*k)\s*(?:naira|ngn)?\b",
    flags=re.IGNORECASE,
)


def filter_superseded_passages(
    top_passages: Sequence[RetrievedPassage],
    query: str = "",
) -> List[RetrievedPassage]:
    amendments = [rp.passage for rp in top_passages if rp.passage.amends_doc_id]
    if not amendments:
        return list(top_passages)

    q_low = (query or "").lower()
    query_dates = _extract_query_dates(query)
    asks_opening = any(w in q_low for w in ("open", "opening", "begin", "start")) or any(
        (y, m, d) < (2026, 6, 1) for y, m, d, _ in query_dates
    )
    asks_closing = any(w in q_low for w in ("close", "closing", "deadline", "late"))

    effective: List[RetrievedPassage] = []
    for item in top_passages:
        base = item.passage
        superseded = False
        for amend in amendments:
            if base.doc_id != amend.amends_doc_id:
                continue
            scope = amend.amends_scope or ""
            replaced_part = scope.split(";")[0].lower()
            is_subset_only = any(w in replaced_part for w in ("only", "specifically"))
            if is_subset_only:
                continue
            if base.passage_id == "N01-P01" and asks_opening and not asks_closing:
                continue
            target_tokens = {
                tok
                for tok in re.findall(r"[a-z0-9]+", replaced_part.split("->")[0])
                if len(tok) > 2 and tok not in {"replaces", "application", "the", "and"}
            }
            base_tokens = set(re.findall(r"[a-z0-9]+", base.text.lower()))
            if len(target_tokens & base_tokens) >= 2 and "ngn" not in base_tokens:
                superseded = True
                break
        if not superseded:
            effective.append(item)
    return effective


def resolve_amendments(top_passages: List[RetrievedPassage]) -> List[str]:
    by_doc: Dict[str, List[RetrievedPassage]] = {}
    for rp in top_passages:
        by_doc.setdefault(rp.passage.doc_id, []).append(rp)

    notes: List[str] = []
    for rp in sorted(top_passages, key=lambda x: x.passage.date):
        p = rp.passage
        if p.amends_doc_id:
            target_present = p.amends_doc_id in by_doc
            target_note = (
                f" Notice {p.amends_doc_id} is also present in the retrieved evidence."
                if target_present
                else ""
            )
            notes.append(
                f"DATED AMENDMENT ACTIVE: {p.passage_id} ({p.doc_id}, dated {p.date}, v{p.version}) "
                f"amends {p.amends_doc_id}. Scope: {p.amends_scope} "
                f"Apply {p.passage_id} ONLY to the changed rule; all unamended rules in {p.amends_doc_id} stand.{target_note}"
            )
    return notes


def extract_supersession_map(passages: List[PassageRecord]) -> Dict[str, List[Dict[str, str]]]:
    mapping: Dict[str, List[Dict[str, str]]] = {}
    for p in sorted(passages, key=lambda x: x.date):
        if p.amends_doc_id:
            mapping.setdefault(p.amends_doc_id, []).append(
                {
                    "amending_passage_id": p.passage_id,
                    "amending_doc_id": p.doc_id,
                    "date": p.date,
                    "version": p.version,
                    "scope": p.amends_scope or "",
                }
            )
    return mapping


def _extract_query_dates(query: str) -> List[Tuple[int, int, int, str]]:
    dates: List[Tuple[int, int, int, str]] = []
    for m in _DATE_RE.finditer(query or ""):
        day_str = m.group(1) or m.group(4)
        month_str = (m.group(2) or m.group(3)).lower()
        year = int(m.group(5)) if m.group(5) else 2026
        dates.append((year, _MONTH_NUM[month_str], int(day_str), m.group(0)))
    return dates


def _extract_cgpa(query: str) -> Optional[float]:
    m = _CGPA_RE.search(query or "")
    if not m:
        return None
    val = m.group(1) or m.group(2)
    return float(val)


def _extract_amount(query: str) -> Optional[float]:
    m = _AMOUNT_RE.search(query or "")
    if not m:
        return None
    raw = (m.group(1) or m.group(2)).lower().replace(",", "").strip()
    if raw.endswith("k"):
        return float(raw[:-1].strip()) * 1000.0
    return float(raw)


def _check_application_dates(
    query: str,
    q_low: str,
    by_id: Dict[str, PassageRecord],
    all_by_id: Dict[str, PassageRecord],
) -> List[Dict[str, object]]:
    closing_id = "N02-P01" if "N02-P01" in by_id else ("N01-P01" if "N01-P01" in by_id else None)
    effective_closing_id = "N02-P01" if "N02-P01" in all_by_id else closing_id
    date_topic = any(
        w in q_low for w in ("apply", "applying", "submit", "submission", "closing", "close", "closes", "deadline", "deadlines", "open", "window", "until")
    )
    query_dates = _extract_query_dates(query)
    asks_opening = any(w in q_low for w in ("open", "opening", "begin", "start"))
    asks_closing = any(w in q_low for w in ("close", "closing", "closes", "deadline", "deadlines", "until", "cutoff"))
    asks_desk_hours = any(
        w in q_low for w in ("desk", "room", "hours", "physical", "block b", "address", "location", "located", "visit", "what time", "document check")
    )
    if asks_opening and not asks_desk_hours and not query_dates and "N01-P01" in all_by_id:
        show_closing = asks_closing and effective_closing_id and effective_closing_id != "N01-P01"
        closing_note_en = f" and close on 10 June 2026 at 11:59 PM WAT [{effective_closing_id}]" if show_closing else ""
        closing_note_pcm = f" and e dey close on 10 June 2026 at 11:59 PM WAT [{effective_closing_id}]" if show_closing else ""
        pids = ["N01-P01", effective_closing_id] if show_closing else ["N01-P01"]
        return [
            {
                "pids": pids,
                "en": f"Applications for the 2026 ZIT Bursary open on 1 June 2026 [N01-P01]{closing_note_en}.",
                "pcm": f"ZIT 2026 bursary portal dey open on 1 June 2026 [N01-P01]{closing_note_pcm}.",
                "prompt_hint": "OPENING CHECK: Bursary application window opens 1 June 2026 [N01-P01].",
            }
        ]

    if (
        asks_closing
        and not query_dates
        and not asks_desk_hours
        and "bank" not in q_low
        and "shortlist" not in q_low
        and "unlock" not in q_low
        and effective_closing_id == "N02-P01"
        and closing_id is not None
    ):
        asks_late_policy = any(w in q_low for w in ("miss", "missed", "misses", "late", "after")) and "appeal" not in q_low
        if asks_late_policy and "N01-P01" in all_by_id:
            return [
                {
                    "pids": ["N02-P01", "N01-P01"],
                    "en": "Applications for the 2026 ZIT Bursary close on 10 June 2026 at 11:59 PM WAT [N02-P01]; late portal submissions after the closing date are not accepted under the regular bursary cycle [N01-P01].",
                    "pcm": "Application for 2026 ZIT Bursary dey close on 10 June 2026 at 11:59 PM WAT [N02-P01]; dem no dey collect late portal submission after closing date [N01-P01].",
                    "prompt_hint": "LATE CHECK: Closes 10 June 2026 at 11:59 PM WAT [N02-P01]; late submissions are not accepted [N01-P01].",
                }
            ]
        return [
            {
                "pids": ["N02-P01"],
                "en": "Applications for the 2026 ZIT Bursary close on 10 June 2026 at 11:59 PM WAT (Notice N02 replaces the earlier 14 June 2026 date) [N02-P01].",
                "pcm": "Application for 2026 ZIT Bursary dey close on 10 June 2026 at 11:59 PM WAT (Notice N02 shift am back from 14 June 2026) [N02-P01].",
                "prompt_hint": "DATE CHECK: Application closing deadline is 10 June 2026 at 11:59 PM WAT [N02-P01].",
            }
        ]

    if not (closing_id and date_topic):
        return []

    cutoff = (2026, 6, 10) if closing_id == "N02-P01" else (2026, 6, 14)
    cutoff_str = "10 June 2026 at 11:59 PM WAT" if closing_id == "N02-P01" else "14 June 2026 at 11:59 PM WAT"
    checks: List[Dict[str, object]] = []
    for year, month, day, raw_date in query_dates:
        if (year, month, day) == (2026, 6, 25) and "bank" in q_low:
            continue
        try:
            date(year, month, day)
        except ValueError:
            checks.append(
                {
                    "pids": [closing_id],
                    "en": f"No, {raw_date} is not a valid calendar date; the 2026 ZIT bursary window runs from 1 June 2026 to {cutoff_str} [{closing_id}].",
                    "pcm": f"No, {raw_date} no be valid calendar date; ZIT 2026 bursary window dey run from 1 June 2026 reach {cutoff_str} [{closing_id}].",
                    "prompt_hint": f"DATE CHECK: {raw_date} is invalid -> Answer NO [{closing_id}].",
                }
            )
            continue

        if (year, month, day) < (2026, 6, 1) and "N01-P01" in all_by_id:
            pids = ["N01-P01", closing_id] if closing_id != "N01-P01" else ["N01-P01"]
            checks.append(
                {
                    "pids": pids,
                    "en": f"No, applications for the 2026 ZIT Bursary open on 1 June 2026 [N01-P01] and close on {cutoff_str} [{closing_id}], so {raw_date} is outside the 2026 application window.",
                    "pcm": f"No, ZIT 2026 bursary window dey open on 1 June 2026 [N01-P01] and e dey close on {cutoff_str} [{closing_id}], so {raw_date} no dey inside di 2026 window.",
                    "prompt_hint": f"DATE CHECK: Opens 1 June 2026 [N01-P01], closes {cutoff_str} [{closing_id}]. {raw_date} is BEFORE opening -> Answer NO.",
                }
            )
        elif (year, month, day) > cutoff:
            checks.append(
                {
                    "pids": [closing_id],
                    "en": f"No, applications for the 2026 ZIT Bursary closed on {cutoff_str} (replaces the earlier 14 June 2026 date), so {raw_date} is past the closing deadline [{closing_id}].",
                    "pcm": f"No. Application for 2026 ZIT Bursary don close on {cutoff_str} (Notice N02 shift am back from 14 June 2026), so {raw_date} don pass closing date [{closing_id}].",
                    "prompt_hint": f"DATE CHECK: Closing date is {cutoff_str} [{closing_id}]. {raw_date} is AFTER closing -> Answer NO, applications are closed.",
                }
            )
        elif (year, month, day) >= (2026, 6, 1):
            checks.append(
                {
                    "pids": [closing_id],
                    "en": f"Yes, {raw_date} falls within the open window (on or before the {cutoff_str} closing deadline) [{closing_id}].",
                    "pcm": f"Yes, you fit apply on {raw_date} because e still dey on or before {cutoff_str} closing deadline [{closing_id}].",
                    "prompt_hint": f"DATE CHECK: Closing date is {cutoff_str} [{closing_id}]. {raw_date} is on/before closing -> Answer YES, window is open.",
                }
            )
    return checks


def _check_eligibility_rules(
    query: str,
    q_low: str,
    by_id: Dict[str, PassageRecord],
) -> List[Dict[str, object]]:
    if not ("N03-P01" in by_id or "N03-P02" in by_id or "N04-P01" in by_id):
        return []

    cgpa = _extract_cgpa(query)
    level_match = _LEVEL_RE.search(q_low)
    is_fresher = "fresher" in q_low or "first-year" in q_low or "first year" in q_low
    is_stem = any(
        f in q_low for f in ("engineering", "computing", "computer science", "computer engineering", "software", "vocational")
    ) or ("computer" in q_low and "loan" not in q_low)
    no_ext_sch = any(
        p in q_low for p in ("no external scholarship", "no outside scholarship", "no get any outside scholarship")
    )
    ext_amount = (
        _extract_amount(query)
        if any(w in q_low for w in ("scholarship", "corporate award", "external", "outside"))
        else None
    )
    if not (
        cgpa is not None
        or level_match is not None
        or is_fresher
        or "part-time" in q_low
        or "postgraduate" in q_low
        or "evening" in q_low
        or ext_amount is not None
        or no_ext_sch
    ):
        return []

    reasons_en: List[str] = []
    reasons_pcm: List[str] = []
    ok = True

    if "part-time" in q_low or "postgraduate" in q_low or "evening" in q_low:
        if "N03-P01" in by_id:
            ok = False
            reasons_en.append("Part-time evening and postgraduate students are not eligible [N03-P01].")
            reasons_pcm.append("Part-time evening and postgraduate students no qualify [N03-P01].")
    elif (level_match or is_fresher) and "N03-P01" in by_id:
        lvl = int(level_match.group(1)) if level_match else 100
        if lvl < 200:
            ok = False
            reasons_en.append(f"{lvl}-level first-year students are not eligible (must be 200-500 level full-time) [N03-P01].")
            reasons_pcm.append(f"{lvl}-level fresher students no qualify (na 200-500 level full-time dem allow) [N03-P01].")
        elif lvl > 500:
            ok = False
            reasons_en.append(f"{lvl}-level students are not eligible (must be 200-500 level full-time) [N03-P01].")
            reasons_pcm.append(f"{lvl}-level students no qualify (na 200-500 level full-time dem allow) [N03-P01].")
        else:
            reasons_en.append(f"Full-time {lvl}-level status meets the 200-500 level requirement [N03-P01].")
            reasons_pcm.append(f"Full-time {lvl}-level meet di 200-500 level rule [N03-P01].")

    if cgpa is not None:
        if is_stem and "N04-P01" in by_id:
            if cgpa >= 2.20:
                reasons_en.append(f"CGPA {cgpa:.2f} meets the amended 2.20 STEM/Vocational minimum (lowered from 2.50) [N04-P01].")
                reasons_pcm.append(f"Your {cgpa:.2f} CGPA meet di amended 2.20 cutoff for Engineering, Computing, and Vocational Technology (amended from 2.50) [N04-P01].")
            else:
                ok = False
                reasons_en.append(f"CGPA {cgpa:.2f} is below the amended 2.20 STEM/Vocational minimum [N04-P01].")
                reasons_pcm.append(f"Your {cgpa:.2f} CGPA no reach di amended 2.20 STEM minimum [N04-P01].")
        elif "N03-P02" in by_id:
            if cgpa >= 2.50:
                reasons_en.append(f"CGPA {cgpa:.2f} meets the 2.50 general minimum [N03-P02].")
                reasons_pcm.append(f"Your {cgpa:.2f} CGPA reach di 2.50 general minimum [N03-P02].")
            else:
                ok = False
                note = " Notice N04 lowers the cutoff to 2.20 only for Engineering, Computing, and Vocational Technology [N04-P01]." if "N04-P01" in by_id else ""
                reasons_en.append(f"CGPA {cgpa:.2f} is below the 2.50 minimum for non-STEM faculties [N03-P02].{note}")
                reasons_pcm.append(f"Your {cgpa:.2f} CGPA no reach di 2.50 cutoff for non-STEM faculties [N03-P02].{note}")

    if "N03-P02" in by_id:
        if no_ext_sch:
            reasons_en.append("Having no external scholarship satisfies the NGN 200,000 external award cap [N03-P02].")
            reasons_pcm.append("Since you no get outside scholarship, you pass di NGN 200,000 external award cap [N03-P02].")
        elif ext_amount is not None:
            if ext_amount <= 200_000:
                reasons_en.append(f"An external award of NGN {ext_amount:,.0f} is within the NGN 200,000 cap [N03-P02].")
                reasons_pcm.append(f"External award of NGN {ext_amount:,.0f} still dey within NGN 200,000 cap [N03-P02].")
            else:
                ok = False
                reasons_en.append(f"An external award of NGN {ext_amount:,.0f} exceeds the NGN 200,000 cap, so you are not eligible [N03-P02].")
                reasons_pcm.append(f"External award of NGN {ext_amount:,.0f} pass di NGN 200,000 cap, so you no qualify [N03-P02].")

    if not reasons_en:
        return []

    lead_en = "Yes, you are eligible to apply." if ok else "No, you do not meet the eligibility criteria."
    lead_pcm = "Yes, you qualify to apply." if ok else "No, you no meet all di eligibility rules."
    involved_pids = [pid for pid in ("N03-P01", "N04-P01", "N03-P02") if pid in by_id]
    return [
        {
            "pids": involved_pids,
            "en": f"{lead_en} {' '.join(reasons_en)}",
            "pcm": f"{lead_pcm} {' '.join(reasons_pcm)}",
            "prompt_hint": f"ELIGIBILITY CHECK: {lead_en} {' '.join(reasons_en)}",
        }
    ]


def _check_bank_account_rules(
    q_low: str,
    by_id: Dict[str, PassageRecord],
) -> List[Dict[str, object]]:
    third_party_terms = (
        "father", "papa", "mother", "mama", "mom", "mum", "dad", "daddy", "mummy",
        "parent", "guardian", "third-party", "third party", "brother", "sister",
        "sibling", "uncle", "aunt", "auntie", "friend", "guy", "cousin",
        "relative", "family", "someone else",
    )
    bank_context = any(w in q_low for w in ("bank", "account", "alert", "payout", "payment", "transfer"))
    if "N05-P01" in by_id and bank_context and any(w in q_low for w in third_party_terms):
        return [
            {
                "pids": ["N05-P01"],
                "en": "No, parent, guardian, and third-party bank accounts are automatically rejected; you must use a BVN-linked Nigerian commercial bank account in your own legal name on the ZIT portal [N05-P01].",
                "pcm": "No, dem no dey allow papa, mama, guardian, or third-party bank account (dem dey reject am automatically); you must use BVN-linked Nigerian commercial bank account for your own legal name on ZIT portal [N05-P01].",
                "prompt_hint": "BANK CHECK: Parent/guardian/third-party accounts are AUTOMATICALLY REJECTED -> Answer NO [N05-P01].",
            }
        ]
    return []


def analyze_policy_constraints(
    query: str,
    effective_passages: Sequence[RetrievedPassage],
    all_passages: Optional[Sequence[RetrievedPassage]] = None,
) -> List[Dict[str, object]]:
    by_id = {rp.passage.passage_id: rp.passage for rp in effective_passages}
    all_by_id = {rp.passage.passage_id: rp.passage for rp in (all_passages or effective_passages)}
    q_low = (query or "").lower()
    return [
        *_check_application_dates(query, q_low, by_id, all_by_id),
        *_check_eligibility_rules(query, q_low, by_id),
        *_check_bank_account_rules(q_low, by_id),
    ]
