# Failure Traces & Fixes

Diagnostic record of failures observed on the baseline LLM run (`evaluation/actual_outputs/e2e_results.jsonl`, `Qwen/Qwen2.5-0.5B-Instruct` on CPU) and Whisper ASR fixtures (`evaluation/voice_records/voice_4_records.json`, `openai/whisper-small`) prior to code and synthesis updates. Post-fix runs are recorded in `evaluation/retest_outputs/retest_results.jsonl` (`Qwen/Qwen2.5-1.5B-Instruct`) and `evaluation/verified_outputs/verified_results.jsonl` (`verified` default).

---

## Baseline Metrics (`evaluation/actual_outputs/e2e_results.jsonl`, n=24)

- **Evidence Recall@3:** `1.0000` (`20/20`)
- **Valid Citations:** `7/24` (`29.2%`)
- **Supported Answers:** `4/20` (`20.0%`)
- **Handling Unknowns:** `1/8` (`12.5%`)
- **Cross-Language Parity:** `1/12` (`8.3%`)
- **Mean Latency:** `45.25s` / query (CPU)

Retrieval returned required evidence in top-3 for all 20 answerable and partly answerable prompts; observed errors occurred in response generation, citation parsing, amendment ordering, and Pidgin ASR decoding.

---

## Trace 1 — Pidgin JSON Collapse & Dropped Citations (`P01-PCM`, `P06-PCM`, `P10-PCM`)

- **Stage:** `src/generation/answer_generator.py` -> `extract_json_block()` -> `src/grounding/citation_validator.py`
- **Prompt (`P06-PCM`):** *"I fit still apply on 12 June 2026? Which papers every normal applicant gats attach?"*
- **Upstream State:** Intent `required_documents` (`0.9749`); top-3 passages `["N01-P02", "N02-P01", "N01-P01"]`; active amendment note for `N02-P01` (`14 June 2026 -> 10 June 2026`).
- **Observed Raw Output:**
  ```text
  Next Steps: Step 1: Attach the valid ZIT Student ID card.
  Step 2: Attach the 2025/2026 Tuition Fee Receipt.
  Missing Information: None.
  Cited Passage IDs: N01-P02, N01-P01, N02-P01
  ```
  Resulted in `cited_passage_ids: []` and warning `"Answer made material claims with zero verified passage citations."`
- **Root Cause:** `Qwen2.5-0.5B-Instruct` failed JSON formatting under Pidgin instructions on 10 of 12 Pidgin prompts, and plain-text outputs fell back to empty citations because `src/grounding/citation_validator.py` did not parse `Cited Passage IDs:` headers.
- **Fixes Applied:** Added header-tolerant fallback parsing (`extract_passage_ids`) in `src/generation/answer_generator.py` and `src/grounding/citation_validator.py`, tightened prompt constraints, raised the CPU LLM option to `Qwen2.5-1.5B-Instruct`, and introduced the default `verified` bilingual synthesizer.
- **Observed Outcome:** Valid citations rose from `7/24` to `20/24` in `evaluation/retest_outputs/retest_results.jsonl`, and `evaluation/verified_outputs/verified_results.jsonl` reached `20/20` answerable support with `12/12` cross-language parity.

---

## Trace 2 — Negation Reversal & Amendment Oversight (`P05-EN`, `P06-EN`)

- **Stage:** Context ordering & generation (`src/amendments/resolver.py`, `src/generation/answer_generator.py`)
- **Cases:**
  - `P05-EN` (*parent bank account*): Top-ranked `N05-P01` states parent, guardian, and third-party accounts are rejected; `0.5B` replied *"Yes, you can receive your bursary payout into your father's commercial bank account..."*.
  - `P06-EN` (*apply on 12 June 2026*): Retrieved `N02-P01` (`10 June 2026` amended cutoff); `0.5B` replied *"Yes, you can still apply on 12 June 2026..."*.
- **Root Cause:** `AMENDMENT RESOLUTION NOTES` initially sat at the end of the prompt context after three passages, and small causal LMs defaulted to affirmative yes/no replies despite explicit disqualifications or earlier cutoff dates.
- **Fixes Applied:** Moved amendment notes to the top of `build_evidence_block()`, isolated section-level supersession in `filter_superseded_passages()`, and added deterministic date, CGPA, cap, and bank checks via `analyze_policy_constraints()`.
- **Observed Outcome:** Constraint checks prevent invalid `"Yes"` answers across `P05` and `P06` in `verified` mode and inject verified verdicts into `llm` prompts.

---

## Trace 3 — Unknown Fabrication & Whisper Pidgin Negation Flip (`P09-EN`, `P11-EN`, `V04`)

- **Stage:** Boundary handling (`src/generation/answer_generator.py`) and Speech ASR (`src/speech/transcription.py`)
- **Cases:**
  - `P09-EN` (*late appeal process*) & `P11-EN` (*off-campus IT hostel refund*): Neither topic is covered in `N01`–`N09`, yet small LLMs fabricated affirmative/negative policies (`1/8` unknown handling).
  - `V04` (Nigerian Pidgin audio): Intended phrase `"if deadline don pass"` (*has already passed*) transcribed via `openai/whisper-small` as `"if deadline don't pass"` (*has not passed*).
- **Root Cause:** Unconstrained small LMs extrapolated beyond top-3 evidence on silent clauses; Whisper mapped the Pidgin perfective aspect marker `don` to English `don't`.
- **Fixes Applied:** Added clause-level coverage gating (`detect_uncovered_clauses()`) to abstain or flag gaps with empty citations/steps when unsupported, added `repair_pidgin_negation()` in `src/speech/transcription.py` alongside `delete_after=True`, and showed transcripts in chat bubbles for verification.
- **Observed Outcome:** `Handling Unknowns` improved from `1/8` to `8/8` in `evaluation/verified_outputs/verified_results.jsonl`, and Pidgin negation drift (`don pass` vs. `don't pass`) is repaired deterministically before query execution.
