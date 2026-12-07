"""Recompute exact rubric metrics from evaluation/actual_outputs/e2e_results.jsonl."""

import argparse
import json
from pathlib import Path

from src.config import E2E_RESULTS_PATH
from src.evaluation.metrics import compute_aggregates


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute CampusDesk AI end-to-end metrics.")
    parser.add_argument("--input", type=Path, default=E2E_RESULTS_PATH)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = compute_aggregates(records)
    m = summary["metrics"]
    print("=== CampusDesk AI Recomputed Evaluation Metrics ===")
    print(f"Source file             : {args.input}")
    print(f"Evidence Recall@3       : {m['evidence_recall_at_3']['score']:.4f} (over {m['evidence_recall_at_3']['denominator']} prompts)")
    print(f"Supported Answers       : {m['supported_answers']['count']} / {m['supported_answers']['denominator']} ({m['supported_answers']['rate']:.1%})")
    print(f"Handling Unknowns       : {m['handling_unknowns']['count']} / {m['handling_unknowns']['denominator']} ({m['handling_unknowns']['rate']:.1%})")
    print(f"Cross-Language Agreement: {m['consistency_across_languages']['count']} / {m['consistency_across_languages']['denominator']} ({m['consistency_across_languages']['rate']:.1%})")
    print("\nMarking Rule:\n" + summary["marking_rule"])


if __name__ == "__main__":
    main()

