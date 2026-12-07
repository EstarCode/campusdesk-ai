"""Verify zero family-ID leakage, split balance, language coverage, and manifest integrity."""

import json
import re
from collections import Counter

import pandas as pd

from src.config import (
    GOLD_ANSWERS_PATH,
    INTENT_DATASET_PATH,
    INTENT_LABELS,
    PASSAGES_PATH,
    SOURCE_MANIFEST_PATH,
)
from src.document_processing.chunker import load_passages


def normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", s.lower()).strip()


def verify_all() -> dict:
    manifest = pd.read_csv(SOURCE_MANIFEST_PATH)
    passages = load_passages(PASSAGES_PATH)
    formats = set(manifest["format"].str.lower())
    assert len(manifest) >= 8, f"Expected >= 8 notices, got {len(manifest)}"
    assert len(formats) >= 2, f"Expected >= 2 formats, got {formats}"
    assert len({p.passage_id for p in passages}) == len(passages), "Duplicate passage_id detected"

    df = pd.read_csv(INTENT_DATASET_PATH)
    assert len(df) >= 120, f"Expected >= 120 examples, got {len(df)}"
    assert set(df["intent"].unique()) == set(INTENT_LABELS), "Missing intents"

    split_families = {
        sp: set(df[df["split"] == sp]["family_id"])
        for sp in ["train", "val", "test"]
    }
    assert split_families["train"].isdisjoint(split_families["val"]), "Train/Val family overlap!"
    assert split_families["train"].isdisjoint(split_families["test"]), "Train/Test family overlap!"
    assert split_families["val"].isdisjoint(split_families["test"]), "Val/Test family overlap!"

    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        assert set(sub["intent"].unique()) == set(INTENT_LABELS), f"{sp} missing intents"
        assert set(sub["language"].unique()) == {"English", "Nigerian Pidgin"}, f"{sp} missing languages"

    split_texts = {
        sp: set(df[df["split"] == sp]["text"].map(normalize_text))
        for sp in ["train", "val", "test"]
    }
    assert split_texts["train"].isdisjoint(split_texts["test"]), "Duplicate text across train/test!"
    assert split_texts["val"].isdisjoint(split_texts["test"]), "Duplicate text across val/test!"

    heldout_overlap = 0
    if GOLD_ANSWERS_PATH.exists():
        pairs = json.loads(GOLD_ANSWERS_PATH.read_text(encoding="utf-8"))
        heldout_texts = set()
        for pair in pairs:
            heldout_texts.add(normalize_text(pair["english_prompt"]))
            heldout_texts.add(normalize_text(pair["pidgin_prompt"]))
        all_intent_texts = set(df["text"].map(normalize_text))
        overlap = heldout_texts & all_intent_texts
        heldout_overlap = len(overlap)
        assert heldout_overlap == 0, f"Held-out overlap with intent dataset: {overlap}"

    summary = {
        "num_sources": len(manifest),
        "formats": sorted(formats),
        "num_passages": len(passages),
        "num_intent_examples": len(df),
        "num_families": int(df["family_id"].nunique()),
        "split_counts": df["split"].value_counts().to_dict(),
        "intent_counts_overall": df["intent"].value_counts().to_dict(),
        "intent_counts_by_split": {
            sp: Counter(df[df["split"] == sp]["intent"]) for sp in ["train", "val", "test"]
        },
        "language_counts": df["language"].value_counts().to_dict(),
        "family_overlap_count": 0,
        "heldout_text_overlap": heldout_overlap,
    }
    print(json.dumps(summary, indent=2, default=dict))
    return summary


if __name__ == "__main__":
    verify_all()
