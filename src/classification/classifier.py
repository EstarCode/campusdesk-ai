import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from src.classification.model_loader import (
    load_finetuned_encoder,
    load_tfidf_baseline,
)
from src.config import DEFAULT_DEPLOYED_CLASSIFIER, FINE_TUNED_DIR, TFIDF_MODEL_PATH
from src.schemas import IntentPrediction


_SHORT_QUERY_INTENT_CUES: Dict[str, frozenset] = {
    "deadlines": frozenset({"deadline", "deadlines", "when", "date", "dates", "closing", "close", "closes", "until", "wen", "time", "late"}),
    "fees": frozenset({"fee", "fees", "pay", "payment", "cost", "price", "much", "money", "naira", "bank", "account", "stipend", "fee?", "refund", "papa", "mama", "father", "mother", "guardian"}),
    "required_documents": frozenset({"document", "documents", "paper", "papers", "attach", "upload", "id", "receipt", "letter", "affidavit", "doc"}),
    "eligibility": frozenset({"eligible", "eligibility", "qualify", "cgpa", "gpa", "level", "scholarship", "full-time", "minimum"}),
}

_SHORT_QUERY_MAX_TOKENS = 6


def _apply_short_query_lexicon(
    text: str, label: str, confidence: float, prob_map: Dict[str, float]
) -> tuple:
    tokens = [t.strip("?.,!").lower() for t in text.split()]
    tokens = [t for t in tokens if t]
    if not tokens or len(tokens) > _SHORT_QUERY_MAX_TOKENS:
        return label, confidence
    matches = {
        intent: sum(1 for t in tokens if t in cues)
        for intent, cues in _SHORT_QUERY_INTENT_CUES.items()
    }
    best_intent = max(matches, key=matches.get)
    best_count = matches[best_intent]
    if best_count == 0 or matches.get(label, 0) >= best_count or best_intent == label:
        return label, confidence
    corrected_conf = max(prob_map.get(best_intent, 0.0), 0.6)
    return best_intent, corrected_conf


class TfidfIntentClassifier:
    def __init__(self, model_path: Path = TFIDF_MODEL_PATH):
        self.pipeline = load_tfidf_baseline(model_path)
        self.model_name = "TF-IDF + LogisticRegression (Baseline)"

    def predict(self, text: str) -> IntentPrediction:
        start = time.perf_counter()
        probs = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        prob_map = {cls: float(p) for cls, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        label, confidence = _apply_short_query_lexicon(
            text, classes[best_idx], float(probs[best_idx]), prob_map
        )
        elapsed = (time.perf_counter() - start) * 1000.0
        return IntentPrediction(
            label=label,
            confidence=confidence,
            probabilities=prob_map,
            model_used=self.model_name,
            latency_ms=round(elapsed, 2),
        )


class EncoderIntentClassifier:
    def __init__(
        self,
        model_dir: Path = FINE_TUNED_DIR,
        label_map_path: Optional[Path] = None,
    ):
        self.tokenizer, self.model, self.id2label, self.device = load_finetuned_encoder(
            model_dir=model_dir,
            label_map_path=label_map_path,
        )
        self.model_name = "Fine-tuned Encoder (Davlan/afro-xlmr-small)"

    @torch.inference_mode()
    def predict(self, text: str) -> IntentPrediction:
        start = time.perf_counter()
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        prob_map = {self.id2label[i]: float(probs[i]) for i in range(len(probs))}
        best_idx = int(np.argmax(probs))
        label, confidence = _apply_short_query_lexicon(
            text, self.id2label[best_idx], float(probs[best_idx]), prob_map
        )
        elapsed = (time.perf_counter() - start) * 1000.0
        return IntentPrediction(
            label=label,
            confidence=confidence,
            probabilities=prob_map,
            model_used=self.model_name,
            latency_ms=round(elapsed, 2),
        )


_CLASSIFIER_CACHE: Dict[str, object] = {}


def get_classifier(choice: Optional[str] = None):
    selected = (choice or DEFAULT_DEPLOYED_CLASSIFIER).lower()
    if selected not in {"encoder", "baseline"}:
        raise ValueError(f"Unknown classifier choice '{selected}'. Use 'encoder' or 'baseline'.")
    if selected not in _CLASSIFIER_CACHE:
        if selected == "encoder":
            _CLASSIFIER_CACHE[selected] = EncoderIntentClassifier()
        else:
            _CLASSIFIER_CACHE[selected] = TfidfIntentClassifier()
    return _CLASSIFIER_CACHE[selected]


def clear_classifier_cache() -> None:
    _CLASSIFIER_CACHE.clear()
