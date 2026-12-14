import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import FINE_TUNED_DIR, INTENT_LABELS, LABEL_MAP_PATH, TFIDF_MODEL_PATH, resolve_torch_device


def load_tfidf_baseline(model_path: Path = TFIDF_MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Baseline artifact not found at {model_path}. Run scripts/train_classifiers.py first."
        )
    return joblib.load(model_path)


def load_label_map(label_map_path: Path = LABEL_MAP_PATH) -> Dict[int, str]:
    if label_map_path.exists():
        data = json.loads(label_map_path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in data["id2label"].items()}
    return {idx: lbl for idx, lbl in enumerate(INTENT_LABELS)}


def load_finetuned_encoder(
    model_dir: Path = FINE_TUNED_DIR,
    label_map_path: Optional[Path] = None,
) -> Tuple[AutoTokenizer, AutoModelForSequenceClassification, Dict[int, str], str]:
    if not model_dir.exists() or not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Fine-tuned encoder checkpoint not found at {model_dir}. "
            "Run scripts/train_classifiers.py first."
        )
    effective_label_map = label_map_path or (model_dir / "label_map.json")
    id2label = load_label_map(effective_label_map)
    device = resolve_torch_device(allow_zerogpu_cuda=False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    return tokenizer, model, id2label, device
