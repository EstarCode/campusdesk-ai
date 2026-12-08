---
language:
  - en
  - pcm
license: mit
tags:
  - bursary
  - intent-classification
  - nigerian-pidgin
  - retrieval-augmented-generation
  - rag
  - synthetic
  - multilingual
task_categories:
  - text-classification
size_categories:
  - n<1K
---

# CampusDesk AI — Dataset

Bilingual (English + Nigerian Pidgin Creole) intent classification and passage retrieval dataset for a university bursary RAG system.

## Files

| File | Description |
|---|---|
| `intent_dataset.csv` | 136 labelled intent samples (4 classes, 88/24/24 split) |
| `passages.jsonl` | 17 knowledge-base passages extracted from 9 source documents |
| `source_manifest.csv` | Metadata manifest for the 9 source documents |

## Intent Classes

`deadlines`, `eligibility`, `required_documents`, `fees`

## Dataset Details

- **136 total samples** — 68 English, 68 Nigerian Pidgin
- **34 samples per intent** — balanced across all 4 classes (22 train / 6 val / 6 test per intent)
- **Zero family overlap** across train/val/test splits (no leakage)
- All samples are **synthetic** — no real student PII

## Source Documents

9 synthetic ZIT (fictional university) documents (8 PDFs + 1 CSV) covering bursary policy, eligibility tiers, required documents, fees, and deadlines.

## Related Model

- 🤖 Classifier: [campusdesk-ai-intent-classifier](https://huggingface.co/Estarcode/campusdesk-ai-intent-classifier)

