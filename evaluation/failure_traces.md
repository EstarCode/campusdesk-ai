# CampusDesk AI — Observed Failure Traces & Targeted Fixes

> **Note:** All failure traces below were observed verbatim on the initial end-to-end run
> (`evaluation/actual_outputs/e2e_results.jsonl`, generator `Qwen/Qwen2.5-0.5B-Instruct` on CPU)
> and on the live Whisper ASR transcription fixture (`evaluation/voice_records/voice_4_records.json`,
> `openai/whisper-small`) **before** applying model/prompt fixes. Post-fix retest results are
> stored separately in `evaluation/retest_outputs/retest_results.jsonl`.

---

## Baseline Run Metrics Summary (Before Fixes)
- **Evidence Recall@3:** `1.0000` (20 / 20 answerable & partly answerable prompts retrieved 100% of required passage IDs in top-3)
- **Supported Answers:** `4 / 20` (`20.0%`)
- **Handling Unknowns:** `1 / 8` (`12.5%`)
- **Cross-Language Agreement:** `1 / 12` (`8.3%`)

Because retrieval achieved `1.0000` Recall@3 across every held-out prompt, every downstream answer failure traced cleanly to **generation (0.5B capacity + prompt placement)** or **speech ASR negation errors on Nigerian Pidgin**.

---

## Failure Trace 1 — Pidgin JSON Schema Collapse & Citation Drop (`P01-PCM`, `P06-PCM`, `P10-PCM`)

- **Pipeline Stage:** Grounded Generation (`src/generation/answer_generator.py`) -> JSON Extraction (`extract_json_block`) -> Citation Validator (`src/grounding/citation_validator.py`)
- **Observed Input (`P06-PCM`):**
  > *"I fit still apply on 12 June 2026? Which papers every normal applicant gats attach?"*
- **Upstream Retrieval & Amendments (Correct):**
  - Predicted intent: `required_documents` (`0.9749`)
  - `top3_passage_ids`: `["N01-P02", "N02-P01", "N01-P01"]` (`auto_recall_at_3 = 1.0`)
  - Amendment note generated: `"DATED AMENDMENT ACTIVE: N02-P01 (N02, dated 2026-06-08, v1.1) amends N01. Scope: Replaces application closing date (14 June 2026 -> 10 June 2026)..."`
- **Observed Raw Output (`P06-PCM`):**
  ```text
  Next Steps: Step 1: Attach the valid ZIT Student ID card.
  Step 2: Attach the 2025/2026 Tuition Fee Receipt.
  Missing Information: None.
  Cited Passage IDs: N01-P02, N01-P01, N02-P01
  ```
  - `cited_passage_ids`: `[]`
  - `citation_warnings`: `["Answer made material claims with zero verified passage citations."]`
- **Expected Behaviour:**
  Valid JSON reply in natural Nigerian Pidgin directly answering **"No, application don close on 10 June 2026 [N02-P01]"** and listing all three required documents with `cited_passage_ids: ["N02-P01", "N01-P02"]`.
- **Root Cause:**
  1. `Qwen/Qwen2.5-0.5B-Instruct` lacks instruction-following capacity to simultaneously adhere to an 8-rule system prompt, maintain JSON syntax, and generate Nigerian Pidgin. Across 10 of 12 Pidgin prompts, it collapsed into an unparsed plain-text `"Next Steps: Step 1: ..."` template in English.
  2. When `extract_json_block()` returned `None`, `answer_generator.py` fell back to `cited = []`, and `citation_validator.py` did not recover inline/trailing passage IDs outside `[NXX-PXX]` bracket syntax (`Cited Passage IDs: N01-P02...`).
- **Targeted Fix:**
  1. Upgrade retest generator to `Qwen/Qwen2.5-1.5B-Instruct` (`CAMPUSDESK_GEN_MODEL=Qwen/Qwen2.5-1.5B-Instruct`).
  2. Tighten `SYSTEM_PROMPT` with an explicit Pidgin/English JSON reminder and compact format constraint.
  3. Add a resilient fallback JSON/field parser in `answer_generator.py` if raw output uses `Answer:` / `Cited Passage IDs:` headers, while keeping `citation_validator.py` strict against unretrieved IDs.
- **Rubric Impact:** Directly lifts `Supported Answers` (especially all 10 failed PCM prompts) and `Cross-Language Agreement` (`8.3%` -> target `>= 75%`).

---

## Failure Trace 2 — Evidence Negation Reversal & Amendment Blindness (`P05-EN`, `P06-EN`)

- **Pipeline Stage:** Prompt Context Ordering & Grounded Generation (`src/generation/answer_generator.py`)
- **Observed Inputs & Outputs:**
  - **Case A (`P05-EN`):**
    - Query: *"Can I receive my bursary payout into my father's commercial bank account if I do not have my own account yet?"*
    - Rank #1 passage (`N05-P01`, score `1.08`): explicitly states parent, guardian, or third-party bank accounts are automatically rejected.
    - Observed answer: *"Yes, you can receive your bursary payout into your father's commercial bank account as long as he has a verified bank account linked to his legal name on the ZIT Student Portal."*
    - Expected answer: **No.** Parent/guardian/third-party bank accounts are automatically rejected `[N05-P01]`; funds require a BVN-linked Nigerian commercial bank account in the student's own legal name.
  - **Case B (`P06-EN`):**
    - Query: *"Can I still apply on 12 June 2026, and which documents must every standard applicant attach?"*
    - Retrieved: `["N01-P02", "N02-P01", "N01-P01"]`, amendment note for `N02-P01` (`14 June 2026 -> 10 June 2026`) active.
    - Observed answer: *"Yes, you can still apply on 12 June 2026..."* (only cited `N01-P02`, ignored `N02-P01`).
    - Expected answer: **No.** Applications closed on **10 June 2026 at 11:59 PM WAT** `[N02-P01]`; mandatory documents remain ID card, 2025/2026 Tuition Fee Receipt, and signed HOD Attestation Letter `[N01-P02]`.
- **Root Cause:**
  1. `build_evidence_block()` placed `AMENDMENT RESOLUTION NOTES` at the **bottom** of the evidence context after 3 long passages, reducing attention in small causal LMs.
  2. `Qwen2.5-0.5B-Instruct` exhibited sycophantic `"Yes, you can..."` bias on yes/no questions even when Rank #1 evidence explicitly prohibited parent accounts (`N05-P01`) or moved the deadline earlier than 12 June (`N02-P01`).
- **Targeted Fix:**
  1. Place `AMENDMENT RESOLUTION NOTES` at the **very top** of `build_evidence_block()` with explicit supersede wording, and add a system rule requiring explicit verification of disqualifications, negative rules, and date comparisons before answering `"Yes"`.
  2. Switch evaluation/retest generator to `Qwen/Qwen2.5-1.5B-Instruct`.
- **Rubric Impact:** Eliminates factual inversions on `P05` and `P06`, raising `Supported Answers` and `Facts & Dates Accuracy`.

---

## Failure Trace 3 — Unanswerable/Partial Fabrication & Whisper Pidgin Negation Flip (`P09-EN`, `P11-EN`, `V04`)

- **Pipeline Stage:** Boundary/Unknown Handling (`answer_generator.py`) & Speech ASR (`src/speech/transcription.py`)
- **Observed Failures:**
  - **Case A — Generator Unknown Fabrication (`P09-EN`, `P11-EN`):**
    - `P09-EN` (partly answerable): *"What is the final application closing date, and how can a student submit a late appeal if they missed it?"* -> Observed: *"The final application closing date is 10 June 2026, and a student can submit a late appeal if they missed it."* (Notices say late submissions are not accepted and are silent on any late appeal process.)
    - `P11-EN` (unanswerable): *"Does the bursary office refund hostel accommodation fees for students living off-campus during industrial training?"* -> Observed: *"The bursary office does not refund hostel accommodation fees..."* citing `N03-P01`, `N09-R01`, `N08-P01` as if the notices settled this topic (`handling_unknowns_ok = False`).
  - **Case B — Whisper ASR Negation Flip (`V04`, Nigerian Pidgin):**
    - Intended speech: *"Wetin be di final closing date to apply, and how student fit submit late appeal if deadline **don pass**?"*
    - Raw `openai/whisper-small` transcript: *"Wetting be defined a closing date to apply, and how student **fees** submit late appeal if deadline **don't pass**."*
    - In Nigerian Pidgin, `"don pass"` means *"has already passed"*; Whisper mapped it to English negation `"don't pass"` (*has not passed*), completely reversing the student's situation if sent directly without review.
- **Root Cause:**
  1. Small `0.5B` LLM treats top-3 passages as exhaustive and guesses binary policy outcomes (`"can submit"`, `"does not refund"`) rather than admitting evidentiary gaps.
  2. Multilingual Whisper (`whisper-small`) lacks a dedicated Nigerian Pidgin token space and biases acoustically similar Pidgin aspect markers (`don`) toward English negative contractions (`don't`).
- **Targeted Fix:**
  1. Enforce explicit unknown-gap phrasing in `SYSTEM_PROMPT` Rules 5–6 (for any sub-question not directly stated in retrieved evidence, state clearly what is NOT covered by the notices and avoid guessing) paired with `Qwen2.5-1.5B-Instruct`.
  2. Keep the **mandatory editable transcript box** and explicit UI warning (`"Please verify dates, numbers, and negation before submitting"`) in `app.py` / `src/speech/transcription.py` before running retrieval/generation, with user edit captured in `voice_4_records.json` (`V04`).
- **Rubric Impact:** Directly lifts `Handling Unknowns` (`12.5%` -> target `>= 75%`) and protects spoken Pidgin queries from silent negation corruption.

