---
title: CampusDesk AI
emoji: 🎓
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
language:
  - en
  - pcm
license: mit
tags:
  - rag
  - retrieval-augmented-generation
  - intent-classification
  - nigerian-pidgin
  - multilingual
  - gradio
  - bursary
  - afro-xlmr
---

# CampusDesk AI — Bilingual & Voice Campus Bursary Helpdesk (ZIT)

CampusDesk AI is an end-to-end **bilingual (English & Nigerian Pidgin)**, voice-enabled Retrieval-Augmented Generation (RAG) assistant built for the fictional **Zaria Institute of Technology (ZIT) Student Bursary & Welfare Office**. It combines intent classification (`TF-IDF + LogisticRegression` vs. fine-tuned `Davlan/afro-xlmr-small`), hybrid dense + lexical passage retrieval with sub-query fusion, deterministic amendment resolution (`N02 -> N01`, `N04 -> N03`) and policy constraint checks, citation validation, and local Whisper speech transcription in a Gradio web app and a single all-in-one Google Colab notebook.

---

## Architecture Overview

```text
User Query (Text or Voice Audio via Whisper ASR -> Editable Transcript Box)
   │
   ▼
[1. Query Planner]        src/pipeline/query_planner.py
   │  ├─ Bilingual cue detection (English / Nigerian Pidgin)
   │  └─ Clause splitter (full query + coherent sub-queries)
   ▼
[2. Intent Classifier]    src/classification/classifier.py
   │  ├─ Baseline: TF-IDF (char_wb, C=2.0) + LogisticRegression
   │  └─ Encoder:  Fine-tuned Davlan/afro-xlmr-small (4 intents)
   ▼
[3. Hybrid Retriever]     src/retrieval/retriever.py
   │  ├─ Dense:   intfloat/multilingual-e5-small (cosine over passage_embeddings.npz)
   │  ├─ Lexical: BM25Okapi with Pidgin term bridging (bm25_corpus.json)
   │  └─ Rerank:  0.62*dense + 0.38*BM25 + 0.08*intent_bonus (max-pooled sub-queries, top-3)
   ▼
[4. Amendment & Policy]   src/amendments/resolver.py
   │  ├─ Scopes dated amendments (hides superseded N01-P01 while preserving N01-P02 & N03-P02)
   │  └─ Evaluates closing-date, CGPA/STEM, external scholarship cap, and parent-bank constraints
   ▼
[5. Response Synthesizer] src/generation/answer_generator.py
   │  ├─ Default `verified` mode: Bilingual grounded English/Pidgin reply + next_steps + gap flags
   │  └─ Optional `llm` mode (Colab GPU / env): Qwen2.5 + pre-verified checks + safe fallback
   ▼
[6. Citation Validator]   src/grounding/citation_validator.py
      └─ Strips hallucinated passage IDs, syncs inline [PASSAGE_ID] tags, enforces empty steps on unknowns
```

---

## Directory Structure

```text
capstone/
├── data/
│   ├── raw/pdf/                  # 8 synthetic ZIT bursary PDF notices (N01–N08)
│   ├── raw/csv/                  # bursary_fees_and_tiers.csv (N09)
│   ├── processed/passages.jsonl  # 17 deterministic section/row passages (N01-P01 .. N09-R06)
│   ├── manifests/source_manifest.csv
│   └── intent_dataset.csv        # 136 bilingual requests across 64 families (88 train / 24 val / 24 test)
├── notebooks/
│   └── CampusDesk_AI_Colab.ipynb # Unified executed all-in-one Colab & local notebook
├── artifacts/
│   ├── baseline/tfidf_baseline.joblib
│   ├── fine_tuned/               # Saved Davlan/afro-xlmr-small checkpoint, tokenizer & label_map.json
│   └── classifier_comparison.json
├── indexes/
│   ├── passage_embeddings.npz    # Multilingual-E5 embeddings
│   └── bm25_corpus.json          # BM25 tokenized index
├── src/
│   ├── config.py
│   ├── schemas.py
│   ├── classification/           # classifier.py, model_loader.py
│   ├── document_processing/      # extractors.py, chunker.py, index_builder.py
│   ├── retrieval/                # bm25.py, semantic.py, reranker.py, retriever.py
│   ├── amendments/               # resolver.py
│   ├── generation/               # answer_generator.py
│   ├── speech/                   # transcription.py
│   ├── grounding/                # citation_validator.py
│   ├── pipeline/                 # query_planner.py, orchestrator.py
│   └── evaluation/               # metrics.py
├── evaluation/
│   ├── gold_answers.json         # 12 held-out bilingual evaluation pairs (24 prompts)
│   ├── test_scenarios.csv
│   ├── actual_outputs/e2e_results.jsonl
│   ├── retest_outputs/retest_results.jsonl
│   ├── verified_outputs/verified_results.jsonl
│   ├── voice_records/            # 4 Nigerian-accented WAVs + voice_4_records.json
│   ├── failure_traces.md
│   └── recompute_metrics.py
├── tests/                        # Unit & integration tests (pytest)
├── scripts/                      # Corpus, dataset, training, index, voice, eval, judgement, and report CLIs
├── report/technical_report.pdf   # 2-page technical report
├── app.py                        # Gradio web UI
└── requirements.txt
```

---

## Quick Start

### 1. Environment Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Full Pipeline Rebuild & Local Gradio Launch
```powershell
.venv\Scripts\python.exe -m scripts.build_corpus
.venv\Scripts\python.exe -m scripts.build_intent_dataset
.venv\Scripts\python.exe -m scripts.train_classifiers
.venv\Scripts\python.exe -m scripts.build_index
.venv\Scripts\python.exe app.py
```
Open `http://127.0.0.1:7860` in your browser.

- **Verified Bilingual Mode (Default):** Fast (`~0.14s/query` CPU), answers in genuine English or Nigerian Pidgin with inline `[PASSAGE_ID]` citations, grounded `next_steps` checklists, scoped amendment handling, and explicit unknown-clause flags.
- **Experimental LLM Mode (`CAMPUSDESK_RESPONSE_MODE=llm` or Gradio Diagnostic Accordion):** Uses `Qwen/Qwen2.5-1.5B-Instruct` (CPU) or `Qwen/Qwen2.5-3B-Instruct` (CUDA GPU) guided by pre-verified policy constraints and citation validation.
- **Offline Cache Default:** Models load from local Hugging Face cache (`local_files_only=True`). Set `CAMPUSDESK_ALLOW_MODEL_DOWNLOADS=1` once when preparing a fresh machine.

### 3. Deployment (Hugging Face Spaces / Docker / Cloud)
- **Hugging Face Spaces:** Push this repository (with Git LFS enabled for `model.safetensors`, indexes, PDFs, and WAV fixtures) to a Gradio Space (`sdk: gradio`, `app_file: app.py` are configured above). Spaces sets `SPACE_ID`, which automatically binds `0.0.0.0` and enables model downloads for `intfloat/multilingual-e5-small` and `openai/whisper-small`.
- **Docker / Render / Cloud Hosts:** Start with `python app.py` and set `CAMPUSDESK_ALLOW_MODEL_DOWNLOADS=1`; `PORT` and `0.0.0.0` host binding are detected automatically.
- **Hardware Footprint:** Default `verified` mode runs comfortably on CPU (~2.5 GB RAM); optional `llm` mode (`Qwen/Qwen2.5-1.5B-Instruct` or `3B`) recommends GPU acceleration.

### 4. Single Google Colab Workflow
Upload or open [`notebooks/CampusDesk_AI_Colab.ipynb`](notebooks/CampusDesk_AI_Colab.ipynb) directly in **Google Colab**:
- Auto-clones `https://github.com/EstarCode/campusdesk-ai.git` (with Git LFS checkpoint/index support) when run on Colab
- Runs dataset verification, classifier comparison (`RETRAIN_MODELS=True` optional), worked acceptance & edge-case tests, voice privacy check, metric recomputation, and optionally launches a shareable Gradio UI (`LAUNCH_DEMO=True`)

### 5. Loading the Saved Fine-Tuned Classifier Programmatically
```python
from src.classification.classifier import EncoderIntentClassifier

clf = EncoderIntentClassifier()  # loads checkpoint and label_map.json from artifacts/fine_tuned/
pred = clf.predict("I fit still apply on 12 June 2026? Which papers I need carry?")
print(pred.label, pred.confidence, pred.probabilities)
```

---

## Evaluation & Tests

### Intent Classification Results (`artifacts/classifier_comparison.json`)
Dataset: 136 requests across 64 families (`88 train / 24 val / 24 test`, `0` family overlap, balanced `6` test examples per intent).

| Model | Settings | Val Macro-F1 | Test Macro-F1 | Latency / Query | Confused Test Cases |
|---|---|---:|---:|---:|---:|
| **TF-IDF + LogisticRegression (Baseline)** | `char_wb`, `C=2.0` | `0.8325` | `0.9143` | `0.096 ms` | 2 (`REQ-031`, `REQ-032`) |
| **Fine-Tuned `Davlan/afro-xlmr-small`** | `lr=5e-5`, `8 epochs`, `seed=42` | `1.0000` | `1.0000` | `55.436 ms` | 0 |

**Deployed Classifier Choice:** Fine-tuned `Davlan/afro-xlmr-small` (`Test Macro-F1 = 1.0000`), because `~55 ms` per query is negligible inside a multi-stage RAG assistant while eliminating cross-lingual confusion on temporal/document boundaries.

### End-to-End Bilingual Evaluation (24 Held-Out Prompts)
| Run (Artifact Path) | Evidence Recall@3 | Valid Citations | Supported Answers | Handling Unknowns | Cross-Language Parity |
|---|---:|---:|---:|---:|---:|
| **Initial LLM Baseline (`Qwen2.5-0.5B`)** (`evaluation/actual_outputs/e2e_results.jsonl`) | `1.0000` (20/20) | `7/24` (`29.2%`) | `4/20` (`20.0%`) | `1/8` (`12.5%`) | `1/12` (`8.3%`) |
| **Post-Fix LLM Retest (`Qwen2.5-1.5B`)** (`evaluation/retest_outputs/retest_results.jsonl`) | `1.0000` (20/20) | `20/24` (`83.3%`) | `8/20` (`40.0%`) | `1/8` (`12.5%`) | `3/12` (`25.0%`) |
| **Verified Bilingual Default** (`evaluation/verified_outputs/verified_results.jsonl`) | `1.0000` (20/20) | `20/20` answerable (`0/4` on unanswerable abstentions) | `20/20` (`100.0%`) | `8/8` (`100.0%`) | `12/12` (`100.0%`) |

### Verification Commands
```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\python.exe -m scripts.verify_dataset
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\actual_outputs\e2e_results.jsonl
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\retest_outputs\retest_results.jsonl
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\verified_outputs\verified_results.jsonl
.venv\Scripts\python.exe -m scripts.build_report
```

---

## Privacy & Safe-Testing Policy
- **Voice Audio Privacy (`delete_after=True`):** Spoken audio is transcribed locally via `openai/whisper-small` (`local_files_only=True` by default) into an editable verification box and deleted immediately afterward (`Path.unlink()`).
- **Zero Disk Persistence:** Live student queries and transcripts stay strictly in memory during an active session.
- **Zero Real PII:** All PDF/CSV notices and Nigerian-accented synthetic WAV fixtures (`evaluation/voice_records/`) use fictional Zaria Institute of Technology (ZIT) data.
