"""Query planner decomposing multi-part student requests and detecting Pidgin cues."""

import re
from typing import List

from src.schemas import QueryPlan

PIDGIN_MARKERS = {
    "wetin", "fit", "dey", "don", "abeg", "wey", "gats", "dem",
    "na", "papa", "mama", "moni", "comot", "abi", "dis", "make", "carry",
}

PIDGIN_PHRASES = (
    "i fit", "no fit", "fit still", "need carry", "go pay", "go do", "go open",
    "be di", "for dis", "wey i", "wey e", "don close", "don loss", "fit apply",
    "which day", "make student",
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[?;]+"
    r"|,\s*(?:and|also|plus)\s+"
    r"|\s+(?:and|also|plus)\s+(?=(?:what|when|where|which|who|why|how|can|could|do|does|is|are|am|will|if|wetin|i\s+fit|dem|na|no|make|student)\b)",
    flags=re.IGNORECASE,
)


def detect_language_hint(query: str) -> str:
    """Heuristically classify a query as English or Nigerian Pidgin."""
    lowered = query.lower()
    if any(phrase in lowered for phrase in PIDGIN_PHRASES):
        return "Nigerian Pidgin"
    tokens = set(re.findall(r"[a-z]+", lowered))
    return "Nigerian Pidgin" if len(tokens & PIDGIN_MARKERS) >= 2 else "English"


def split_subqueries(query: str) -> List[str]:
    """Split multi-clause questions on genuine clause boundaries while preserving full query first."""
    clean = query.strip()
    clean_base = clean.rstrip(" ?;,").lower()
    parts = [p.strip(" ?;,") for p in _CLAUSE_SPLIT_RE.split(clean)]
    parts = [p for p in parts if len(p) >= 6]
    ordered = [clean]
    for part in parts:
        if part.lower() != clean_base and part not in ordered:
            ordered.append(part)
    return ordered[:4]


def plan_query(query: str, use_subquery_fusion: bool = True) -> QueryPlan:
    """Validate and decompose a student query into retrieval sub-queries."""
    clean = (query or "").strip()
    if not clean:
        raise ValueError("Please enter or transcribe a question before submitting.")
    subqueries = split_subqueries(clean) if use_subquery_fusion else [clean]
    return QueryPlan(
        original_query=clean,
        subqueries=subqueries,
        is_multipart=len(subqueries) > 1,
        detected_language_hint=detect_language_hint(clean),
    )
