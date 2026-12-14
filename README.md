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

**CampusMind AI** is a bilingual (English and Nigerian Pidgin) text and voice Retrieval-Augmented Generation (RAG) assistant designed for the fictional Zaria Institute of Technology (ZIT) Student Bursary & Welfare Office. It answers policy questions across nine synthetic notices and fee schedules, tracks partial dated amendments, runs deterministic eligibility and deadline checks, transcribes spoken voice notes with Whisper, and abstains cleanly when evidence is missing.

- **Live Demo:** [Hugging Face Space (`Estarcode/campusmind-ai`)](https://huggingface.co/spaces/Estarcode/campusmind-ai)
- **Interactive Notebook:** [`notebooks/CampusMind_AI_Colab.ipynb`](notebooks/CampusMind_AI_Colab.ipynb)
- **Technical Summary:** [`report/technical_report.pdf`](report/technical_report.pdf)

---

## Problem Statement and Design Solutions

University bursary enquiries pose four practical failure modes for standard chatbots and naive keyword search. CampusMind AI addresses each constraint explicitly in code rather than relying solely on unconstrained language-model generation.

- **Bilingual Phrasing and Code-Switching (`English` / `Nigerian Pidgin`):** Students phrase dates, documents, and fees naturally across both languages (*"I fit still apply on 12 June 2026? Which paper I need carry?"*). CampusMind AI combines character- and transformer-level bilingual intent classification (`Davlan/afro-xlmr-small`) with Pidgin lexical bridging inside `BM25Okapi` alongside multilingual dense embeddings (`intfloat/multilingual-e5-small`).
- **Voice Input and ASR Negation Drift:** Spoken Pidgin queries can suffer transcription distortion on negation markers (for example *"deadline don pass"* misheard as *"deadline don't pass"*). `src/speech/transcription.py` normalizes audio to 16 kHz mono, repairs targeted Pidgin negation drift via regex post-processing, and deletes temporary audio files immediately in `finally`.
- **Partial Policy Amendments Without Repealing Base Notices:** Notice `N02` revises the closing date in `N01` (`14 June 2026` moved to `10 June 2026`), and Notice `N04` lowers the CGPA cutoff in `N03` (`2.50` lowered to `2.20`) solely for Engineering, Computing, and Vocational Technology. Replacing an entire base notice would erase unamended mandatory documents (`N01-P02`) and external scholarship rules (`N03-P02`). `src/amendments/resolver.py` scopes supersession strictly to altered clauses while keeping non-superseded passages intact and validating concrete dates, CGPAs, student levels, external awards, and bank-account ownership.
- **Unreliable Small-Model Grounding on CPU:** On held-out testing, small local causal LLMs struggled to preserve exact citations, numbers, and refusals on uncovered clauses. CampusMind AI defaults to `verified` grounded synthesis (`VerifiedResponseGenerator`), enforces post-generation citation filtering (`src/grounding/citation_validator.py`), and falls back safely whenever optional Hugging Face Inference or local causal models emit unsupported passage IDs.

---

## System Architecture

Requests flow linearly through seven modular stages orchestrated by `answer_question()` in `src/pipeline/orchestrator.py`:

1. **Speech Transcription (`src/speech/transcription.py`):** Accepts microphone recordings or uploaded audio files (`.wav`, `.webm`, etc.), rejects silent or sub-0.35s clips, calls Hugging Face cloud Whisper when configured (with automatic local `openai/whisper-small` / `openai/whisper-base` fallback), repairs Pidgin negation drift, and deletes the temporary file immediately.
2. **Query Planning & Optional Query Translation (`src/pipeline/query_planner.py`):** Detects `English` vs. `Nigerian Pidgin` heuristics and splits compound questions into full-query plus focused sub-queries (capped at 4 clauses). When an optional Hugging Face token is active for `Hausa`, `Yoruba`, `Igbo`, or `French`, queries are translated into English for retrieval before localizing the grounded reply.
3. **Intent Classification (`src/classification/classifier.py`):** Routes queries across four intent labels (`deadlines`, `eligibility`, `required_documents`, `fees`) using the fine-tuned `Davlan/afro-xlmr-small` encoder by default (with a `TF-IDF + LogisticRegression` baseline selectable via config).
4. **Hybrid Retrieval (`src/retrieval/retriever.py`):** Combines `intfloat/multilingual-e5-small` cosine similarity (`indexes/passage_embeddings.npz`) with Pidgin-expanded `BM25Okapi` (`indexes/bm25_corpus.json`) across sub-queries (`0.62 * dense + 0.38 * bm25 + 0.08 * intent_bonus`), returning top-3 passages with closing-date recall safeguards.
5. **Amendment Scoping & Constraint Solver (`src/amendments/resolver.py`):** Generates active amendment notices (`N02 -> N01`, `N04 -> N03`), filters superseded clauses, and computes deterministic yes/no verdicts for dates (including invalid calendar dates like `31 June`), level bounds (`200–500`), faculty-specific CGPA thresholds (`2.20` STEM vs. `2.50` general), NGN `200,000` external-award caps, and third-party bank account bans.
6. **Grounded Response Generation (`src/generation/answer_generator.py`):** Synthesizes structured `English` or `Nigerian Pidgin` answers with next steps and explicit uncovered-clause notices in `verified` mode (default), or invokes Hugging Face Inference (`Qwen/Qwen2.5-7B-Instruct` via `src/generation/hf_client.py`) / local `Qwen2.5` when configured, falling back to `verified` synthesis if outputs fail grounding checks.
7. **Citation Validation (`src/grounding/citation_validator.py`):** Strips any citation ID outside the retrieved top-3 set, synchronizes inline citations (`[N02-P01]`), suppresses ungrounded `next_steps` when zero evidence passages support the reply, and renders the clean Gradio 6 conversational response with an expandable `Sources` drawer in `app.py`.

---

## Corpus and Datasets

All policy sources live under `data/` using fictional ZIT bursary records so experiments remain inspectable and privacy-safe:

- **Primary Policy Notices (`data/raw/`):** Eight synthetic PDFs (`N01`–`N08`) covering application windows, compulsory documents, dated amendments, eligibility rules, bank disbursement timelines, indigent/orphan priority documentation, portal upload constraints, and audit holds, plus one CSV fee and grant schedule (`N09`: `data/raw/csv/bursary_fees_and_tiers.csv`).
- **Chunked Retrieval Corpus (`data/processed/passages.jsonl`):** `17` deterministic section/row passages (`N01-P01` through `N09-R06`) indexed with metadata (`doc_id`, `date`, `version`, `intent_hints`, `amends_doc_id`, `amends_scope`) tracked in `data/manifests/source_manifest.csv`.
- **Intent Classification Dataset (`data/intent_dataset.csv`):** `136` balanced synthetic requests (`68` English, `68` Nigerian Pidgin; `34` per class across `deadlines`, `eligibility`, `required_documents`, `fees`) grouped into `64` request families and split `88` train / `24` validation / `24` held-out test (`6` per class, `0` family overlap across splits).

---

## Setup and Deployment

### Local Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env
.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:7860`. By default locally, models load from cache (`CAMPUSMIND_ALLOW_MODEL_DOWNLOADS=0`); set `CAMPUSMIND_ALLOW_MODEL_DOWNLOADS=1` on first run on a clean machine to populate Hugging Face cache weights.

### Rebuilding Corpus, Classifiers, and Indexes

```powershell
.venv\Scripts\python.exe -m scripts.build_corpus
.venv\Scripts\python.exe -m scripts.build_intent_dataset
.venv\Scripts\python.exe -m scripts.train_classifiers
.venv\Scripts\python.exe -m scripts.build_index
```

### Runtime Configuration Variables

Settings are loaded from environment variables or `.env` via `src/config.py`:

- **`CAMPUSMIND_CLASSIFIER`** (default `encoder`): Chooses `encoder` (`Davlan/afro-xlmr-small` checkpoint in `artifacts/fine_tuned/`) or `baseline` (`TF-IDF + LogisticRegression` in `artifacts/baseline/`).
- **`CAMPUSMIND_RESPONSE_MODE`** (default `verified`): Sets `verified` (deterministic rule-scoped bilingual synthesis), `hf` (cloud `InferenceClient` with grounded fallback), or `llm` (local `Qwen/Qwen2.5-1.5B-Instruct` on CPU / `Qwen/Qwen2.5-3B-Instruct` on CUDA).
- **`HF_TOKEN`** (optional, unset by default): Unlocks Hugging Face Inference text generation (`CAMPUSMIND_HF_GEN_MODEL`, default `Qwen/Qwen2.5-7B-Instruct`), remote Whisper ASR (`CAMPUSMIND_HF_ASR_MODEL`, default `openai/whisper-small`), and multilingual translation for `Hausa`, `Yoruba`, `Igbo`, and `French`.
- **`CAMPUSMIND_USE_HF_API` / `CAMPUSMIND_USE_HF_ASR`**: Optional `1` / `0` overrides for remote HF Inference text generation and audio transcription when `HF_TOKEN` is present.
- **`CAMPUSMIND_ALLOW_MODEL_DOWNLOADS`** (default `0` locally, `1` when `SPACE_ID` is set): Controls whether Hugging Face Hub weights may download at runtime.

### Cloud & Notebook Execution

- **Hugging Face Spaces (`Estarcode/campusmind-ai`):** Configured with Gradio `6.32.0` (`sdk: gradio`, `sdk_version: 6.32.0`, `app_file: app.py`). On ZeroGPU Spaces (`SPACES_ZERO_GPU=true`), `resolve_torch_device()` keeps intent and dense retrieval on CPU for low-latency text queries without consuming ZeroGPU quota, while Whisper audio uses `@spaces.GPU` with clean CPU fallback.
- **Google Colab:** [`notebooks/CampusMind_AI_Colab.ipynb`](notebooks/CampusMind_AI_Colab.ipynb) runs end-to-end corpus building, classifier training/evaluation, and an optional public Gradio launch.
- **Container Hosts:** Setting `PORT` or `SPACE_ID` automatically binds Gradio to `0.0.0.0`.

---

## Evaluation and Scope

### Intent Classification (`artifacts/classifier_comparison.json`)

Evaluated on the `24`-sample held-out synthetic split (`6` per intent, `0` request-family overlap):

- **`TF-IDF + LogisticRegression` (`char_wb`, `C=2.0`):** Reached `0.8325` validation Macro-F1 and `0.9143` test Macro-F1 at `0.096 ms/query`, with `2` errors (`REQ-031`, `REQ-032`) where document freshness rules overlapped time terminology.
- **Fine-Tuned `Davlan/afro-xlmr-small` (`lr=5e-5`, `8` epochs, seed `42`):** Reached `1.0000` validation Macro-F1 and `1.0000` test Macro-F1 (`24/24` correct) at `55.436 ms/query` on CPU.

### Held-Out End-to-End Suite (`evaluation/gold_answers.json`)

Measured across `24` prompts (`12` bilingual English / Nigerian Pidgin pairs: `5` direct, `3` cross-document/amendment, `2` partly answerable, `2` unanswerable) and recomputed via `evaluation/recompute_metrics.py`:

- **Baseline LLM (`Qwen2.5-0.5B`, `evaluation/actual_outputs/e2e_results.jsonl`):** `1.0000` Evidence Recall@3 (`20/20`), `4/20` (`20.0%`) supported answers, `1/8` (`12.5%`) handling unknowns, `1/12` (`8.3%`) cross-language agreement.
- **Retest LLM (`Qwen2.5-1.5B`, `evaluation/retest_outputs/retest_results.jsonl`):** `1.0000` Evidence Recall@3 (`20/20`), `8/20` (`40.0%`) supported answers, `1/8` (`12.5%`) handling unknowns, `3/12` (`25.0%`) cross-language agreement.
- **Verified Default Mode (`evaluation/verified_outputs/verified_results.jsonl`):** `1.0000` Evidence Recall@3 (`20/20`), `20/20` (`100.0%`) supported answers, `8/8` (`100.0%`) handling unknowns, `12/12` (`100.0%`) cross-language agreement.

### Known Limitations

- All evaluation numbers come from the `24`-prompt synthetic ZIT benchmark and `24`-sample test split rather than live university production traffic.
- Default `verified` mode uses deterministic templates and constraint rules rather than open-ended prose generation, trading conversational phrasing flexibility for reproducible citations and abstention accuracy.
- Diagnostic analyses of earlier LLM grounding failures and Whisper Pidgin negation errors are documented in [`evaluation/failure_traces.md`](evaluation/failure_traces.md).

---

## Verification

Run the automated test suite (`75` test cases covering retrieval, amendment scoping, intent classification, paraphrase grounding, privacy deletion, HF integration mocks, and UI wiring) plus dataset and metric checks:

```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\python.exe -m scripts.verify_dataset
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\actual_outputs\e2e_results.jsonl
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\retest_outputs\retest_results.jsonl
.venv\Scripts\python.exe -m evaluation.recompute_metrics --input evaluation\verified_outputs\verified_results.jsonl
.venv\Scripts\python.exe -m scripts.build_report
```

---

## Privacy and Synthetic Data

- **Ephemeral Audio Processing:** Uploaded or recorded audio files are deleted immediately after transcription inside `finally` (`Path.unlink()`), leaving no user recordings on disk.
- **In-Memory Sessions:** Live chat prompts and replies are kept in active Gradio session state without writing query logs to storage.
- **Synthetic Policy Corpus:** All PDF notices, CSV schedules, intent requests, and WAV fixtures (`evaluation/voice_records/`) depict the fictional ZIT scenario with no personal student data.

---

## Repository Structure

- **`app.py`:** Gradio `6.32.0` chat application (`Auto` language selector, text + microphone composer, visible starter questions, collapsible `Sources` drawer, ZeroGPU fallback hooks).
- **`src/`:** Core pipeline (`pipeline/`, `speech/`, `classification/`, `retrieval/`, `amendments/`, `generation/`, `grounding/`, `evaluation/`, `document_processing/`, `config.py`, `schemas.py`).
- **`data/`:** Synthetic policy PDFs, CSV schedule, `passages.jsonl`, `source_manifest.csv`, and `intent_dataset.csv`.
- **`artifacts/`:** Trained TF-IDF baseline (`baseline/`), fine-tuned `Davlan/afro-xlmr-small` checkpoint (`fine_tuned/`), and `classifier_comparison.json`.
- **`indexes/`:** Precomputed `passage_embeddings.npz` and `bm25_corpus.json`.
- **`evaluation/`:** Held-out bilingual benchmark (`gold_answers.json`), voice WAV fixtures, run logs, `failure_traces.md`, and `recompute_metrics.py`.
- **`scripts/` & `tests/`:** Data/index/training scripts, PDF report builder (`build_report.py`), and `pytest` verification suite.
- **`notebooks/` & `report/`:** Colab notebook (`CampusMind_AI_Colab.ipynb`) and generated report (`technical_report.pdf`).
