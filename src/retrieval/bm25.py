import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import BM25_INDEX_PATH
from src.schemas import PassageRecord

PIDGIN_LEXICAL_MAP: Dict[str, List[str]] = {
    "moni": ["money", "fee", "ngn", "grant", "stipend", "disbursement", "payout"],
    "money": ["fee", "ngn", "grant", "stipend", "disbursement", "payout", "paid"],
    "paper": ["document", "documents", "letter", "receipt", "id"],
    "papers": ["document", "documents", "letter", "receipt", "id"],
    "carry": ["attach", "submit", "upload"],
    "apply": ["application", "submit", "portal"],
    "form": ["application", "closing", "deadline", "portal", "submit"],
    "until": ["closing", "close", "deadline", "date", "amendment"],
    "loss": ["lost", "missing", "replacement", "re-issuance"],
    "lost": ["loss", "missing", "replacement", "re-issuance"],
    "id": ["student", "card", "replacement"],
    "comot": ["published", "released"],
    "wey": ["which", "that"],
    "papa": ["parent", "guardian", "third-party"],
    "mama": ["parent", "guardian", "third-party"],
    "shift": ["amendment", "replaces", "defer"],
    "fit": ["can", "eligible", "qualify"],
    "qualify": ["eligible", "eligibility", "cgpa"],
    "outside": ["external", "concurrent"],
    "fresher": ["first-year", "100-level"],
    "gats": ["must", "mandatory", "required"],
    "pass": ["exceeding", "maximum"],
    "clear": ["cleared", "clearance", "hold"],
    "alert": ["disbursement", "payout", "bank"],
    "receive": ["disbursed", "disbursement", "payout", "paid", "bank"],
    "check": ["verification", "verify"],
    "day": ["date", "window"],
    "start": ["open", "window"],
    "deadline": ["closing", "date", "amendment", "window"],
    "deadlines": ["closing", "date", "amendment", "window"],
    "close": ["closing", "deadline", "date"],
    "closing": ["close", "deadline", "date", "until", "submit"],
    "closes": ["closing", "deadline", "date"],
    "cost": ["fee", "charge", "ngn", "free"],
    "costs": ["fee", "charge", "ngn", "free"],
    "pay": ["fee", "charge", "processing", "application", "free", "ngn", "payout"],
    "paying": ["fee", "charge", "processing", "application", "free", "ngn", "payout"],
    "charge": ["fee", "ngn", "free", "processing"],
    "charges": ["fee", "ngn", "free", "fine", "hold"],
    "registration": ["application", "processing", "fee", "apply"],
    "rejected": ["rejected", "disqualified", "rejection", "hold"],
    "computer": ["computing", "stem", "cgpa", "engineering"],
    "gpa": ["cgpa", "minimum", "threshold"],
    "fix": ["correction", "re-upload", "unlock", "1500"],
    "edit": ["correction", "re-upload", "unlock", "1500"],
    "change": ["correction", "re-upload", "unlock", "1500", "bank"],
    "modify": ["correction", "re-upload", "unlock", "1500"],
    "correct": ["correction", "re-upload", "unlock", "1500"],
    "mistake": ["correction", "re-upload", "unlock", "1500"],
    "wrong": ["correction", "re-upload", "unlock", "1500"],
    "update": ["correction", "re-upload", "unlock", "1500", "confirm"],
    "textbook": ["books", "equipment", "stipend", "tier"],
    "textbooks": ["books", "equipment", "stipend", "tier"],
    "apparatus": ["books", "equipment", "laboratory", "stipend"],
    "hand": ["cash", "ledger", "tuition", "relief"],
    "cash": ["cash", "ledger", "tuition", "relief"],
    "address": ["block", "room", "desk", "hours", "physical", "verification"],
    "location": ["block", "room", "desk", "hours", "physical", "verification"],
    "located": ["block", "room", "desk", "hours", "physical", "verification"],
    "where": ["block", "room", "desk", "physical", "verification"],
    "visit": ["block", "room", "desk", "hours", "physical", "verification"],
    "hours": ["monday", "friday", "9:00", "3:00", "desk", "room"],
    "time": ["hours", "working", "days", "closing", "date"],
    "owe": ["unresolved", "library", "fine", "hostel", "hold", "cleared"],
    "owed": ["unresolved", "library", "fine", "hostel", "hold", "cleared"],
    "owing": ["unresolved", "library", "fine", "hostel", "hold", "cleared"],
    "debt": ["unresolved", "library", "fine", "hostel", "hold", "cleared"],
    "debts": ["unresolved", "library", "fine", "hostel", "hold", "cleared"],
    "damaged": ["damage", "breakage", "hostel", "laboratory", "hold"],
    "damage": ["hostel", "hold", "clearance", "breakage"],
    "broken": ["breakage", "laboratory", "damage", "hold"],
    "deceased": ["orphaned", "indigent", "affidavit", "hardship"],
    "dead": ["orphaned", "indigent", "affidavit", "hardship"],
    "died": ["orphaned", "indigent", "affidavit", "hardship"],
    "poor": ["indigent", "hardship", "affidavit", "indigency"],
    "poverty": ["indigent", "hardship", "affidavit", "indigency"],
    "hardship": ["indigent", "affidavit", "orphaned", "priority"],
    "parents": ["parent", "guardian", "orphaned", "third-party"],
    "transfer": ["disbursed", "disbursement", "payout", "working", "days", "bank"],
    "send": ["disbursed", "disbursement", "payout", "submit", "upload"],
    "sent": ["disbursed", "disbursement", "payout", "submitted"],
    "miss": ["late", "closing", "deadline", "unconfirmed", "shortlist"],
    "missed": ["late", "closing", "deadline", "unconfirmed", "shortlist"],
    "misses": ["late", "closing", "deadline", "unconfirmed", "shortlist"],
    "cutoff": ["closing", "deadline", "date", "amendment"],
    "family": ["parent", "guardian", "third-party", "account", "hardship"],
    "mom": ["parent", "guardian", "third-party", "account"],
    "mum": ["parent", "guardian", "third-party", "account"],
    "dad": ["parent", "guardian", "third-party", "account"],
    "qualifies": ["eligible", "eligibility", "level", "cgpa"],
    "qualifications": ["eligible", "eligibility", "level", "cgpa"],
    "allowed": ["eligible", "eligibility", "strictly"],
}


def tokenize_with_expansion(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    expanded = list(tokens)
    for tok in tokens:
        if tok in PIDGIN_LEXICAL_MAP:
            expanded.extend(PIDGIN_LEXICAL_MAP[tok])
    return expanded


class BM25Index:
    def __init__(
        self,
        passages: List[PassageRecord],
        search_texts: Optional[List[str]] = None,
        index_path: Optional[Path] = BM25_INDEX_PATH,
        rebuild: bool = False,
    ):
        self.passages = passages
        self.index_path = index_path
        tokenized = self._load_or_build(search_texts=search_texts, rebuild=rebuild)
        self.bm25 = BM25Okapi(tokenized)

    def _load_or_build(
        self,
        search_texts: Optional[List[str]],
        rebuild: bool,
    ) -> List[List[str]]:
        passage_ids = [p.passage_id for p in self.passages]
        if not rebuild and self.index_path is not None and self.index_path.exists():
            cached = json.loads(self.index_path.read_text(encoding="utf-8"))
            if [entry.get("passage_id") for entry in cached] == passage_ids:
                return [entry["tokens"] for entry in cached]

        texts = search_texts if search_texts is not None else [p.text for p in self.passages]
        tokenized = [tokenize_with_expansion(t) for t in texts]
        if self.index_path is not None:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            payload = [
                {"passage_id": p.passage_id, "tokens": toks}
                for p, toks in zip(self.passages, tokenized)
            ]
            self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return tokenized

    def score_normalized(self, query: str) -> np.ndarray:
        raw = np.array(self.bm25.get_scores(tokenize_with_expansion(query)), dtype=np.float32)
        b_max = float(raw.max()) if len(raw) else 0.0
        return raw / (b_max + 1e-8) if b_max > 0 else np.zeros_like(raw)
