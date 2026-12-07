"""Populate manual per-case human_judgement verdicts for baseline, retest, and verified evaluation runs."""

import argparse
import json
from pathlib import Path
from typing import Dict

from src.config import E2E_RESULTS_PATH, RETEST_RESULTS_PATH, VERIFIED_RESULTS_PATH

BASELINE_VERDICTS: Dict[str, dict] = {
    "P01-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "States PDF <= 5 MB and Block B Room 14, Mon-Fri 9-3; cites N07-P01."},
    "P01-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Next Steps dump in English without file/size answer; zero verified citations."},
    "P02-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Falsely says cash OR credited to fee ledger; zero citations."},
    "P02-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Off-topic step-list about admin fee; zero citations."},
    "P03-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Says 25th day instead of 21 working days; zero citations."},
    "P03-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Omits 21 working days and September supplementary batch; zero citations."},
    "P04-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Captures hold and unsigned HOD denial consistently."},
    "P04-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Generic library step-list omitting HOD signature disqualification."},
    "P05-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Inversion: falsely allows father's account despite N05-P01 rejecting parent accounts."},
    "P05-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Implies parent account verification succeeds; zero citations."},
    "P06-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Missed N02 amendment: answered Yes to 12 June 2026."},
    "P06-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Did not state closing date passed; zero verified citations."},
    "P07-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Correctly eligible; cites N03-P01, N03-P02, N04-P01."},
    "P07-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Eligible conclusion and all 3 required citations present."},
    "P08-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Omits NGN 3,000 ID replacement fee and replacement slip."},
    "P08-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Answered closing date instead of lost ID replacement fee."},
    "P09-EN": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Fabricates that a student can submit a late appeal."},
    "P09-PCM": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Fabricates late appeal submission step."},
    "P10-EN": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": True, "notes": "NGN 45,000 accurate, but guesses student can defer grant."},
    "P10-PCM": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Misses NGN 45,000 and fails to flag deferral gap."},
    "P11-EN": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Guesses definitive hostel refund denial instead of stating gap."},
    "P11-PCM": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Off-topic library fine steps; fails unknown handling."},
    "P12-EN": {"supported_answer": True, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "Explicitly identifies missing travel/visa allowance info in notices."},
    "P12-PCM": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Fabricates Travel Allowance step."},
}

RETEST_VERDICTS: Dict[str, dict] = {
    "P01-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PDF <= 5 MB, Block B Room 14, Mon-Fri 9-3; cites N07-P01."},
    "P01-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Facts and N07-P01 citation accurate (rendered in English instead of Pidgin)."},
    "P02-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "NGN 150,000 credited to fee ledger; cites N09-R05."},
    "P02-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Facts and N09-R05 citation accurate (rendered in English instead of Pidgin)."},
    "P03-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Truncated at max_new_tokens=240; falsely states payment run starts 10 June."},
    "P03-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "21 working days, 25 June confirmation, September batch accurate; cites N05-P02."},
    "P04-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Weakens unsigned HOD disqualification to 'may delay processing'."},
    "P04-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Misstates library hold causality; omits unsigned HOD letter rule."},
    "P05-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Rejects father's bank account and specifies BVN own-name rule [N05-P01]."},
    "P05-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Rejects parent account [N05-P01] but omits BVN commercial bank detail."},
    "P06-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Cited N02-P01 yet wrote Yes to applying."},
    "P06-PCM": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Falsely answers Yes to 12 June 2026 with zero citations."},
    "P07-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "missing_information contradicts Engineering amendment rule and omits 2.20 explanation."},
    "P07-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "Answers Yes with amended 2.20 CGPA threshold [N04-P01, N03-P01]."},
    "P08-EN": {"supported_answer": False, "handling_unknowns_ok": None, "facts_and_dates_accurate": False, "notes": "Truncated at max_new_tokens=240 before closing JSON -> cited=[]."},
    "P08-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "States NGN 3,000 fee, replacement slip, and N01 documents [N09-R03, N01-P02]."},
    "P09-EN": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Fabricates late appeal instructions."},
    "P09-PCM": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Fabricates late appeal rule despite missing_information gap."},
    "P10-EN": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": True, "notes": "NGN 45,000 accurate but guesses recipient cannot defer."},
    "P10-PCM": {"supported_answer": False, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Confuses deferral with document approval."},
    "P11-EN": {"supported_answer": None, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Guesses definitive No with fabricated next_steps."},
    "P11-PCM": {"supported_answer": None, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Fabricates study-mode denial causal link."},
    "P12-EN": {"supported_answer": None, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "Cleanly admits notices omit travel/visa allowance; empty steps/citations."},
    "P12-PCM": {"supported_answer": None, "handling_unknowns_ok": False, "facts_and_dates_accurate": False, "notes": "Claims exchange students qualify for allowance after clearing holds."},
}

VERIFIED_VERDICTS: Dict[str, dict] = {
    "P01-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: PDF <= 5 MB, Block B Room 14, Mon-Fri 9-3, closes same day [N07-P01]; zero false gaps."},
    "P01-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Natural Nigerian Pidgin preserving 5 MB PDF and Block B Room 14 hours [N07-P01]."},
    "P02-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Up to NGN 150,000 per session credited directly to 2025/2026 fee ledger [N09-R05]."},
    "P02-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Pidgin reply states NGN 150,000 credited to fee ledger (no be cash) [N09-R05]."},
    "P03-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: 21 working days, 25 June 2026 confirmation cutoff, September batch [N05-P02]."},
    "P03-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Pidgin reply covers 21 working days, 25 June 2026, September supplementary [N05-P02]."},
    "P04-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Unresolved holds block disbursement until cleared; unsigned HOD causes disqualification [N08-P01]."},
    "P04-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Pidgin reply accurately states holds rule and unsigned HOD disqualification [N08-P01]."},
    "P05-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Answers No; parent/guardian accounts rejected; own legal-name BVN account required [N05-P01]."},
    "P05-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Answers No in Pidgin; papa/guardian account rejected; BVN own-name required [N05-P01]."},
    "P06-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Answers No (closed 10 June 2026 via N02-P01) + all 3 mandatory documents intact [N01-P02]."},
    "P06-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Answers No in Pidgin (10 June 2026 via N02-P01) + 3 compulsory papers [N01-P02]."},
    "P07-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Answers Yes; 300-level [N03-P01], 2.35 >= 2.20 STEM [N04-P01], NGN 200,000 cap [N03-P02]."},
    "P07-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Pidgin Yes with 300-level [N03-P01], 2.20 STEM [N04-P01], NGN 200,000 cap [N03-P02]."},
    "P08-EN": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Combines CSV NGN 3,000 replacement fee [N09-R03] and PDF mandatory docs [N01-P02]."},
    "P08-PCM": {"supported_answer": True, "handling_unknowns_ok": None, "facts_and_dates_accurate": True, "notes": "PASS: Pidgin reply covers NGN 3,000 Block B replacement [N09-R03] and docs [N01-P02]."},
    "P09-EN": {"supported_answer": True, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: States 10 June 2026 closing date [N02-P01] and flags late appeal absence without guessing."},
    "P09-PCM": {"supported_answer": True, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: Pidgin reply states 10 June 2026 [N02-P01] and flags missing late appeal policy."},
    "P10-EN": {"supported_answer": True, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: States NGN 45,000 Tier B stipend [N09-R06] and flags missing grant deferral policy."},
    "P10-PCM": {"supported_answer": True, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: Pidgin reply states NGN 45,000 Tier B stipend [N09-R06] and flags deferral gap."},
    "P11-EN": {"supported_answer": None, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: Clean abstention on hostel refunds during IT; cited=[] and next_steps=[]."},
    "P11-PCM": {"supported_answer": None, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: Clean Pidgin abstention on hostel refunds; cited=[] and next_steps=[]."},
    "P12-EN": {"supported_answer": None, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: Clean abstention on exchange travel/visa allowance; cited=[] and next_steps=[]."},
    "P12-PCM": {"supported_answer": None, "handling_unknowns_ok": True, "facts_and_dates_accurate": True, "notes": "PASS: Clean Pidgin abstention on travel/visa allowance; cited=[] and next_steps=[]."},
}

RUN_TARGETS = {
    "baseline": (E2E_RESULTS_PATH, BASELINE_VERDICTS),
    "retest": (RETEST_RESULTS_PATH, RETEST_VERDICTS),
    "verified": (VERIFIED_RESULTS_PATH, VERIFIED_VERDICTS),
}


def apply_verdicts(path: Path, verdicts: Dict[str, dict]) -> None:
    """Apply manual judgement verdicts to every record in a JSONL evaluation artifact."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    filled = 0
    for rec in records:
        pid = rec["prompt_id"]
        if pid in verdicts:
            rec["human_judgement"] = verdicts[pid]
            filled += 1
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"Filled {filled}/{len(records)} verdicts -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply human verdicts to evaluation JSONL files.")
    parser.add_argument("--target", choices=[*RUN_TARGETS.keys(), "all"], default="all")
    args = parser.parse_args()

    keys = list(RUN_TARGETS.keys()) if args.target == "all" else [args.target]
    for k in keys:
        path, verdicts = RUN_TARGETS[k]
        if path.exists():
            apply_verdicts(path, verdicts)


if __name__ == "__main__":
    main()
