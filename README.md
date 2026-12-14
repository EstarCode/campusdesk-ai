---
title: CampusMind AI
emoji: 🎓
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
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

# CampusMind AI

Bilingual (English and Nigerian Pidgin) text and voice Retrieval-Augmented Generation (RAG) helpdesk for the fictional Zaria Institute of Technology (ZIT) Bursary & Welfare Office. Answers student enquiries over 9 synthetic policy notices (`N01`–`N08` PDFs and `N09` CSV, 17 passages) with dated amendment scoping, constraint checks, source citations, and local Whisper transcription.

---

## Architecture

```text
 Student question (typed text or voice note)
    |
    v
 +-------------------+      audio file
 |  Speech model     |<--------------------  mic recording
 |  Whisper ASR      |      (editable transcript shown before submit,
 |  whisper-small    |       temp audio deleted after use)
 +---------+---------+
           | text in English or Nigerian Pidgin
           v
 +-------------------+      +---------------------------+
 |  Query planner    |      |  Retriever                |
 |  language detect  |      |  e5 embeddings + BM25     |
 |  clause splitting |      |  intent bonus, top-3      |
 +---------+---------+      +-------------+-------------+
           |                              ^
           v                              |
 +-------------------+                    |
 | Intent classifier |----- predicted ----+
 | Afro-XLM-R small  |      intent
 | (TF-IDF baseline) |
 +---------+---------+
           |
           v
 +-------------------+      +---------------------------+
 | Amendment resolver|----->|  Response generator       |
 | date / CGPA / bank|      |  verified / hf / llm      |
 | checks            |      |  bilingual answer+steps   |
 +-------------------+      +-------------+-------------+
                                          |
                                          v
                            +---------------------------+
                            |  Citation validator       |
                            |  drops unretrieved IDs    |
                            +-------------+-------------+
                                          |
                                          v
                     Answer with [passage IDs], next steps,
                     and an expandable Sources drawer
```

| Stage | Module | Role |
|---|---|---|
| Voice ASR | `src/speech/transcription.py` | Remote HF Whisper (`HF_TOKEN`) or local `openai/whisper-small` with immediate temp audio deletion |
| Query Planner | `src/pipeline/query_planner.py` | English / Nigerian Pidgin detection and multi-clause query splitting |
| Intent Classifier | `src/classification/classifier.py` | 4-class intent routing (`Davlan/afro-xlmr-small` default; `TF-IDF` baseline) |
| Hybrid Retriever | `src/retrieval/retriever.py` | `multilingual-e5-small` cosine similarity + Pidgin-bridged `BM25Okapi` + soft intent bonus (`+0.08`) |
| Amendment & Policy | `src/amendments/resolver.py` | Scoped amendment resolution (`N02 -> N01`, `N04 -> N03`) and date, CGPA, and bank checks |
| Response Generator | `src/generation/answer_generator.py` | `verified` bilingual synthesizer (default), `hf` (`HF_TOKEN` InferenceClient + translation via `src/generation/hf_client.py`), or local `llm` (`Qwen2.5`) |
| Citation Validator | `src/grounding/citation_validator.py` | Drops unretrieved IDs, syncs citations, clears steps on unanswerable queries |

---

## Repository Layout

| Path | Contents |
|---|---|
| `app.py` | Gradio conversational UI (`Auto` language detection, unified text/mic composer, collapsible `Sources` drawer) |
| `src/` | Pipeline modules, schemas, config (`.env` / `SPACE_ID` aware), and metric utilities |
| `data/` | `data/raw/pdf/` (`N01`–`N08`), `data/raw/csv/bursary_fees_and_tiers.csv` (`N09`), `data/processed/passages.jsonl`, `data/manifests/source_manifest.csv`, `data/intent_dataset.csv` |
| `artifacts/` | Saved TF-IDF baseline (`artifacts/baseline/`), fine-tuned Afro-XLM-R checkpoint (`artifacts/fine_tuned/`), and `artifacts/classifier_comparison.json` |
| `indexes/` | Precomputed `indexes/passage_embeddings.npz` and `indexes/bm25_corpus.json` |
| `evaluation/` | 24 held-out prompts (`evaluation/gold_answers.json`), voice WAV fixtures (`evaluation/voice_records/`), run logs, `evaluation/failure_traces.md`, and `evaluation/recompute_metrics.py` |
| `notebooks/` | Self-contained Colab and local notebook (`notebooks/CampusMind_AI_Colab.ipynb`) |
| `scripts/` | Build, training, evaluation, and PDF report (`scripts/build_report.py`) scripts |
| `tests/` | Unit and integration test suite (`pytest`) |
| `report/` | Compiled 2-page report (`report/technical_report.pdf`) |

---

## Quick Start

### Local Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env
.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:7860`. Models load from local cache by default (`CAMPUSMIND_ALLOW_MODEL_DOWNLOADS=0`); set `CAMPUSMIND_ALLOW_MODEL_DOWNLOADS=1` on a fresh machine for initial downloads.

### Rebuild Data, Models, and Indexes

```powershell
.venv\Scripts\python.exe -m scripts.build_corpus
.venv\Scripts\python.exe -m scripts.build_intent_dataset
.venv\Scripts\python.exe -m scripts.train_classifiers
.venv\Scripts\python.exe -m scripts.build_index
```

### Runtime Configuration

| Environment Variable | Default | Options |
|---|---|---|
| `HF_TOKEN` | Unset | Optional Hugging Face token enabling cloud `InferenceClient` generation, Whisper ASR, and `Hausa`/`Yoruba`/`Igbo`/`French` translation |
| `CAMPUSMIND_CLASSIFIER` | `encoder` | `encoder` (`Davlan/afro-xlmr-small`), `baseline` (TF-IDF) |
| `CAMPUSMIND_RESPONSE_MODE` | `verified` | `verified` (deterministic bilingual synthesis), `hf` (cloud HF `InferenceClient` with verified fallback), `llm` (local `Qwen2.5` or HF API on CPU when `HF_TOKEN` is set) |
| `CAMPUSMIND_HF_GEN_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Hugging Face chat model used when `HF_TOKEN` cloud generation runs |
| `CAMPUSMIND_HF_ASR_MODEL` | `openai/whisper-small` | Hugging Face ASR model used when `HF_TOKEN` cloud Whisper runs |
| `CAMPUSMIND_USE_HF_API` | Auto | `1` / `0` override for remote HF text generation (`InferenceClient`) |
| `CAMPUSMIND_USE_HF_ASR` | `1` when `HF_TOKEN` set | `1` / `0` override for remote HF audio transcription |
| `CAMPUSMIND_GEN_MODEL` | Auto (`1.5B` CPU / `3B` CUDA) | Local Hugging Face causal LM ID (used only when local `llm` mode runs) |
| `CAMPUSMIND_ALLOW_MODEL_DOWNLOADS` | `0` locally / `1` on `SPACE_ID` | `0`, `1` |

### Colab & Deployment

- **Google Colab:** Open [`notebooks/CampusMind_AI_Colab.ipynb`](notebooks/CampusMind_AI_Colab.ipynb) to run corpus verification, model comparison, evaluation checks, and an optional shareable Gradio instance.
- **Hugging Face Spaces / Containers:** Configured via YAML (`sdk: gradio`, `app_file: app.py`). Setting `SPACE_ID` or `PORT` automatically binds `0.0.0.0` and enables Hub cache downloads in `src/config.py`.

---

## Evaluation

### Intent Classification (`artifacts/classifier_comparison.json`)

136 synthetic bilingual requests across 64 request families (`88` train / `24` validation / `24` test; `0` family overlap; 6 test samples per class).

| Model | Configuration | Val Macro-F1 | Test Macro-F1 (n=24) | Latency / Query | Test Errors |
|---|---|---:|---:|---:|---:|
| `TF-IDF + LogisticRegression` | `char_wb`, `C=2.0` | `0.8325` | `0.9143` | `0.096 ms` | 2 (`REQ-031`, `REQ-032`) |
| `Davlan/afro-xlmr-small` | `lr=5e-5`, 8 epochs, seed `42` | `1.0000` | `1.0000` | `55.436 ms` | 0 |

### Held-Out End-to-End Suite (24 Bilingual Prompts)

Evaluated across 12 prompt pairs (5 direct, 3 cross-document/amendment, 2 partly answerable, 2 unanswerable) in English and Nigerian Pidgin.

| Run | Recall@3 | Valid Citations | Supported Answers | Handling Unknowns | Cross-Lang Parity | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline LLM (`evaluation/actual_outputs/e2e_results.jsonl`, `Qwen2.5-0.5B`) | `1.0000` (20/20) | `7/24` (`29.2%`) | `4/20` (`20.0%`) | `1/8` (`12.5%`) | `1/12` (`8.3%`) | `45.25s` |
| Retest LLM (`evaluation/retest_outputs/retest_results.jsonl`, `Qwen2.5-1.5B`) | `1.0000` (20/20) | `20/24` (`83.3%`) | `8/20` (`40.0%`) | `1/8` (`12.5%`) | `3/12` (`25.0%`) | `203.79s` |
| Verified Default (`evaluation/verified_outputs/verified_results.jsonl`) | `1.0000` (20/20) | `20/20` answerable (`0/4` abstained) | `20/20` (`100.0%`) | `8/8` (`100.0%`) | `12/12` (`100.0%`) | `0.14s` |

> **Scope Note:** All metrics above are measured on the synthetic ZIT held-out suite (`evaluation/gold_answers.json`). Default `verified` mode relies on rule-scoped synthesis and constraint checks rather than open-ended generation, which avoids CPU timeouts and unknown fabrication at the cost of fixed phrasing templates. Diagnostic notes on earlier LLM and Whisper ASR errors are recorded in [`evaluation/failure_traces.md`](evaluation/failure_traces.md).

---

## Verification

```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\python.exe -m scripts.verify_dataset
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\actual_outputs\e2e_results.jsonl
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\retest_outputs\retest_results.jsonl
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\verified_outputs\verified_results.jsonl
.venv\Scripts\python.exe -m scripts.build_report
```

---

## Privacy & Synthetic Data

- **Ephemeral Voice Input:** `src/speech/transcription.py` transcribes locally with Whisper (`delete_after=True`) and removes the temporary audio file via `Path.unlink()` in `finally`.
- **In-Memory Session Only:** Live user prompts and transcripts are not written to disk.
- **Synthetic Corpus:** All documents (`data/raw/`), intent samples (`data/intent_dataset.csv`), and audio fixtures (`evaluation/voice_records/`) use fictional ZIT bursary rules with no real student data.
