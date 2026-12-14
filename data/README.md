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

# CampusMind AI — Dataset

Synthetic bilingual (English and Nigerian Pidgin) dataset for intent classification and passage retrieval in the ZIT Bursary Helpdesk capstone project.

## Files

- **`intent_dataset.csv`:** `136` labelled intent requests across `4` classes (`88` train / `24` val / `24` test).
- **`processed/passages.jsonl`:** `17` passages chunked from `9` synthetic policy sources (`N01-P01` through `N09-R06`).
- **`manifests/source_manifest.csv`:** Document metadata, versions, formats, and amendment links (`N02 -> N01`, `N04 -> N03`).
- **`raw/pdf/`:** `8` synthetic ZIT bursary PDF notices (`N01`–`N08`).
- **`raw/csv/bursary_fees_and_tiers.csv`:** Synthetic ZIT fee and grant tier schedule (`N09`).

## Split & Class Distribution

- **Total intent samples:** `136` (`68` English, `68` Nigerian Pidgin)
- **Samples per intent class:** `34` each for `deadlines`, `eligibility`, `required_documents`, and `fees`
- **Split counts:** `88` train / `24` validation / `24` test (`6` per class in validation and test)
- **Request families:** `64` total with `0` family overlap across splits
- **Knowledge sources:** `9` fictional ZIT documents (`8` PDFs and `1` CSV fee table)

## Scope & Privacy

All queries, notices, and fee tables belong to the fictional Zaria Institute of Technology (ZIT) scenario and contain no real institutional or student data.

## Related Model

- Classifier: [Estarcode/campusdesk-ai-intent-classifier](https://huggingface.co/Estarcode/campusdesk-ai-intent-classifier)
