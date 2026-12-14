import os
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv(ROOT_DIR / ".env")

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
LABEL_MAP_PATH = FINE_TUNED_DIR / "label_map.json"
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
TRANSLATION_LANGUAGE_CHOICES = ["Hausa", "Yoruba", "Igbo", "French"]
ALL_LANGUAGE_CHOICES = [*LANGUAGE_CHOICES, *TRANSLATION_LANGUAGE_CHOICES]

RANDOM_SEED = 42
ENCODER_BASE_MODEL_ID = "Davlan/afro-xlmr-small"
EMBEDDING_MODEL_ID = "intfloat/multilingual-e5-small"
GENERATOR_STRONG_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
GENERATOR_COLAB_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
HF_INFERENCE_GEN_MODEL_ID = (os.getenv("CAMPUSMIND_HF_GEN_MODEL") or "Qwen/Qwen2.5-7B-Instruct").strip()
ASR_MODEL_ID = "openai/whisper-small"
ASR_FALLBACK_MODEL_ID = "openai/whisper-base"
HF_INFERENCE_ASR_MODEL_ID = (os.getenv("CAMPUSMIND_HF_ASR_MODEL") or ASR_MODEL_ID).strip()

DEFAULT_DEPLOYED_CLASSIFIER = (
    os.getenv("CAMPUSMIND_CLASSIFIER") or os.getenv("CAMPUSDESK_CLASSIFIER") or "encoder"
).strip().lower()
TOP_K_PASSAGES = 3

_ENV_ALLOW_DOWNLOADS = (
    os.getenv("CAMPUSMIND_ALLOW_MODEL_DOWNLOADS")
    or os.getenv("CAMPUSDESK_ALLOW_MODEL_DOWNLOADS")
    or ""
).strip().lower()
if _ENV_ALLOW_DOWNLOADS in {"1", "true", "yes"}:
    ALLOW_MODEL_DOWNLOADS = True
elif _ENV_ALLOW_DOWNLOADS in {"0", "false", "no"}:
    ALLOW_MODEL_DOWNLOADS = False
else:
    ALLOW_MODEL_DOWNLOADS = bool(os.getenv("SPACE_ID"))

DEFAULT_RESPONSE_MODE = (
    os.getenv("CAMPUSMIND_RESPONSE_MODE") or os.getenv("CAMPUSDESK_RESPONSE_MODE") or "verified"
).strip().lower()
RESPONSE_MODES = {"verified", "llm", "hf"}


def get_hf_token() -> Optional[str]:
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
    return token or None


def is_hf_inference_enabled(explicit_mode: Optional[str] = None) -> bool:
    if not get_hf_token():
        return False
    flag = (os.getenv("CAMPUSMIND_USE_HF_API") or "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    if flag in {"0", "false", "no"}:
        return False
    if explicit_mode == "hf":
        return True
    if explicit_mode == "llm":
        import torch

        return not torch.cuda.is_available()
    return False


def is_hf_asr_enabled() -> bool:
    if not get_hf_token():
        return False
    flag = (os.getenv("CAMPUSMIND_USE_HF_ASR") or "1").strip().lower()
    return flag not in {"0", "false", "no"}


def resolve_torch_device(allow_zerogpu_cuda: bool = False) -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    is_zero_gpu = (os.getenv("SPACES_ZERO_GPU") or "").strip().lower() in {"1", "true", "yes"}
    if is_zero_gpu and not allow_zerogpu_cuda:
        return "cpu"
    return "cuda"
