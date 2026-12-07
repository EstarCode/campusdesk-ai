"""Shared Pydantic schemas across classification, retrieval, amendments, grounding, and evaluation."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


IntentLabel = Literal["deadlines", "eligibility", "required_documents", "fees"]
ReplyLanguage = Literal["English", "Nigerian Pidgin"]


class PassageRecord(BaseModel):
    passage_id: str
    doc_id: str
    title: str
    format: Literal["pdf", "csv"]
    date: str
    version: str
    section_or_row: str
    intent_hints: List[str] = Field(default_factory=list)
    amends_doc_id: Optional[str] = None
    amends_scope: Optional[str] = None
    text: str


class IntentPrediction(BaseModel):
    label: IntentLabel
    confidence: float
    probabilities: Dict[str, float]
    model_used: str
    latency_ms: float


class QueryPlan(BaseModel):
    original_query: str
    subqueries: List[str]
    is_multipart: bool
    detected_language_hint: str


class RetrievedPassage(BaseModel):
    passage: PassageRecord
    score: float
    dense_score: float
    lexical_score: float
    intent_bonus: float
    rank: int


class GroundedAnswer(BaseModel):
    answer: str
    next_steps: List[str] = Field(default_factory=list)
    missing_information: str = "None"
    cited_passage_ids: List[str] = Field(default_factory=list)
    citation_warnings: List[str] = Field(default_factory=list)
    reply_language: ReplyLanguage
    raw_model_output: str = ""
    latency_ms: float = 0.0


class AssistantResponse(BaseModel):
    query: str
    reply_language: ReplyLanguage
    query_plan: QueryPlan
    intent: IntentPrediction
    top_passages: List[RetrievedPassage]
    amendment_notes: List[str] = Field(default_factory=list)
    grounded: GroundedAnswer
    total_latency_ms: float
