"""Central configuration, file paths, and model IDs for CampusDesk AI."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_PDF_DIR = ROOT_DIR / "data" / "raw" / "pdf"
RAW_CSV_DIR = ROOT_DIR / "data" / "raw" / "csv"
DATA_DIR = ROOT_DIR / "data"
MANIFESTS_DIR = DATA_DIR / "manifests"
SOURCE_MANIFEST_PATH = MANIFESTS_DIR / "source_manifest.csv"
PASSAGES_PATH = DATA_DIR / "processed" / "passages.jsonl"
INTENT_DATASET_PATH = DATA_DIR / "intent_dataset.csv"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
BASELINE_DIR = ARTIFACTS_DIR / "baseline"
FINE_TUNED_DIR = ARTIFACTS_DIR / "fine_tuned"
TFIDF_MODEL_PATH = BASELINE_DIR / "tfidf_baseline.joblib"
LABEL_MAP_PATH = ARTIFACTS_DIR / "label_map.json"
CLASSIFIER_COMPARISON_PATH = ARTIFACTS_DIR / "classifier_comparison.json"

EMBEDDINGS_INDEX_PATH = ROOT_DIR / "indexes" / "passage_embeddings.npz"
BM25_INDEX_PATH = ROOT_DIR / "indexes" / "bm25_corpus.json"

TEST_SCENARIOS_CSV_PATH = ROOT_DIR / "evaluation" / "test_scenarios.csv"
GOLD_ANSWERS_PATH = ROOT_DIR / "evaluation" / "gold_answers.json"
VOICE_RECORDS_DIR = ROOT_DIR / "evaluation" / "voice_records"
E2E_RESULTS_PATH = ROOT_DIR / "evaluation" / "actual_outputs" / "e2e_results.jsonl"
RETEST_RESULTS_PATH = ROOT_DIR / "evaluation" / "retest_outputs" / "retest_results.jsonl"
VERIFIED_RESULTS_PATH = ROOT_DIR / "evaluation" / "verified_outputs" / "verified_results.jsonl"
VOICE_RECORDS_JSON_PATH = VOICE_RECORDS_DIR / "voice_4_records.json"

REPORT_DIR = ROOT_DIR / "report"

INTENT_LABELS = ["deadlines", "eligibility", "required_documents", "fees"]
LANGUAGE_CHOICES = ["English", "Nigerian Pidgin"]

RANDOM_SEED = 42
ENCODER_BASE_MODEL_ID = "Davlan/afro-xlmr-small"
EMBEDDING_MODEL_ID = "intfloat/multilingual-e5-small"
GENERATOR_STRONG_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
GENERATOR_COLAB_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ASR_MODEL_ID = "openai/whisper-small"
ASR_FALLBACK_MODEL_ID = "openai/whisper-base"

DEFAULT_DEPLOYED_CLASSIFIER = "encoder"
TOP_K_PASSAGES = 3

ALLOW_MODEL_DOWNLOADS = os.getenv("CAMPUSDESK_ALLOW_MODEL_DOWNLOADS", "").lower() in {
    "1",
    "true",
    "yes",
}

DEFAULT_RESPONSE_MODE = "verified"
RESPONSE_MODES = {"verified", "llm"}
