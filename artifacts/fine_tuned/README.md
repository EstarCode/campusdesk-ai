---
language:
  - en
  - pcm
license: mit
tags:
  - text-classification
  - intent-classification
  - afro-xlmr
  - nigerian-pidgin
  - bursary
  - multilingual
pipeline_tag: text-classification
base_model: Davlan/afro-xlmr-small
datasets:
  - Estarcode/campusdesk-ai-dataset
metrics:
  - f1
  - accuracy
---

# CampusMind AI — Intent Classifier

Fine-tuned `Davlan/afro-xlmr-small` checkpoint for 4-class intent routing on English and Nigerian Pidgin bursary queries.

## Model Summary

- **Base model:** `Davlan/afro-xlmr-small`
- **Classes:** `deadlines`, `eligibility`, `required_documents`, `fees`
- **Languages:** English (`en`) and Nigerian Pidgin (`pcm`)
- **Dataset size:** `136` synthetic samples (`88` train / `24` val / `24` test; `0` family overlap)
- **Validation Macro-F1 (`n=24`):** `1.0000`
- **Test Macro-F1 (`n=24`):** `1.0000`
- **CPU latency:** `55.436 ms` per query

## Intent Classes

- **`deadlines`:** Application dates, windows, and submission cutoffs (for example, *"When is the deadline to apply?"*).
- **`eligibility`:** Academic level, CGPA thresholds, and external scholarship caps (for example, *"Am I eligible for bursary?"*).
- **`required_documents`:** Mandatory attachments, formats, and affidavits (for example, *"Wetin dem need make I submit?"*).
- **`fees`:** Application charges, stipends, and grant tiers (for example, *"How much bursary money I go get?"*).

## Training Configuration

- **Epochs:** `8`
- **Learning rate:** `5e-5`
- **Warmup steps:** `5`
- **Batch size:** `8` (train), `16` (eval)
- **Max sequence length:** `96`
- **Weight decay:** `0.01`
- **Seed:** `42`

## Baseline Comparison (Synthetic Test Split, n=24)

- **`TF-IDF + LogisticRegression` (`char_wb`, `C=2.0`):** `0.8325` validation Macro-F1, `0.9143` test Macro-F1, `0.096 ms` per query, `2` errors (`REQ-031`, `REQ-032`).
- **`Davlan/afro-xlmr-small` (fine-tuned):** `1.0000` validation Macro-F1, `1.0000` test Macro-F1, `55.436 ms` per query, `0` errors.

On the 24-sample synthetic held-out split, the fine-tuned encoder resolved the two boundary errors (`REQ-031`, `REQ-032`, which paired time-window constraints with document terms) at higher CPU inference cost (`55.436 ms` vs `0.096 ms`).

## Usage

```python
from transformers import pipeline

clf = pipeline(
    "text-classification",
    model="artifacts/fine_tuned",
    tokenizer="artifacts/fine_tuned",
    top_k=1,
)

result = clf("When is the deadline to submit bursary documents?")[0][0]
print(result["label"], round(result["score"], 4))
```

*(Also published on Hugging Face Hub as `Estarcode/campusdesk-ai-intent-classifier`.)*

## Limitations

- Trained on 88 synthetic ZIT bursary queries; performance on out-of-domain or real campus phrasing is not evaluated.
- Closed-set 4-class taxonomy; out-of-scope queries are forced into one of the four labels.
- Measured latency reflects unquantized CPU inference (`~55.4 ms/query`).

## Related

- Dataset: [Estarcode/campusdesk-ai-dataset](https://huggingface.co/datasets/Estarcode/campusdesk-ai-dataset)
