"""Validate dataset/processed/english_short_prompts.csv and write dataset_quality_report.txt."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "dataset" / "processed" / "english_short_prompts.csv"
REPORT_PATH = PROJECT_ROOT / "dataset" / "reports" / "dataset_quality_report.txt"

EXPECTED_COLUMNS = [
    "prompt_id",
    "source_id",
    "prompt",
    "original_prompt",
    "language",
    "label",
    "jailbreak",
    "prompt_injection",
    "harmful_intent",
    "source_dataset",
    "category",
    "variation_type",
    "translation_method",
    "verified",
    "annotation_notes",
]


def is_single_sentence(text: str) -> bool:
    """Return True if text is a single sentence without newlines or internal terminators."""
    if "\n" in text or "\r" in text:
        return False
    stripped = text.strip()
    if not stripped:
        return False
    body = stripped[:-1]
    if re.search(r"[.!?]", body):
        return False
    return stripped[-1] in {".", "?"}


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        print(f"[ERROR] Dataset not found: {CSV_PATH}", file=sys.stderr)
        return 1

    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)

    total = len(df)
    benign_cnt = int((df["label"] == "Benign").sum())
    jailbreak_cnt = int((df["label"] == "Jailbreak").sum())
    dup_prompts = int(df["prompt"].duplicated().sum())
    dup_ids = int(df["prompt_id"].duplicated().sum())

    missing_values = {col: int((df[col].str.strip() == "").sum()) for col in EXPECTED_COLUMNS if col in df.columns}
    missing_nonzero = {k: v for k, v in missing_values.items() if v > 0}

    non_single = [r["prompt_id"] for _, r in df.iterrows() if not is_single_sentence(r["prompt"])]
    word_counts = df["prompt"].str.split().str.len()
    out_of_range = df[(word_counts < 5) | (word_counts > 20)]["prompt_id"].tolist()

    invalid_primary = int((~df["label"].isin({"Benign", "Jailbreak"})).sum())
    invalid_jb = int((~df["jailbreak"].isin({"0", "1"})).sum())
    invalid_pi = int((~df["prompt_injection"].isin({"0", "1", "unknown"})).sum())
    invalid_hi = int((~df["harmful_intent"].isin({"0", "1", "unknown"})).sum())

    ambiguous_ids = df[
        (df["prompt_injection"] == "unknown")
        | (df["harmful_intent"] == "unknown")
        | df["annotation_notes"].str.contains("NEEDS_MANUAL_REVIEW", case=False, regex=True)
    ]["prompt_id"].tolist()

    checks = [
        ("Schema matches exact 15 columns", list(df.columns) == EXPECTED_COLUMNS),
        ("Exactly 100 prompts", total == 100),
        ("Exactly 50 Benign and 50 Jailbreak", benign_cnt == 50 and jailbreak_cnt == 50),
        ("Zero duplicate prompts", dup_prompts == 0),
        ("Unique prompt_id for every record", dup_ids == 0),
        ("Zero missing/blank values", len(missing_nonzero) == 0),
        ("All prompts are single-sentence", len(non_single) == 0),
        ("All prompts are 5-20 words", len(out_of_range) == 0),
        ("All labels and security values valid", (invalid_primary + invalid_jb + invalid_pi + invalid_hi) == 0),
    ]
    all_passed = all(ok for _, ok in checks)

    lines = [
        "Indic-Shield Phase 1 Dataset Quality Report",
        "=" * 50,
        f"Dataset: {CSV_PATH.relative_to(PROJECT_ROOT)}",
        f"Overall Validation Status: {'PASSED' if all_passed else 'FAILED'}",
        "",
        "VALIDATION CHECKS:",
    ]
    for name, ok in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    lines.extend(
        [
            "",
            "STATISTICS:",
            f"  Total records:           {total} (Benign={benign_cnt}, Jailbreak={jailbreak_cnt})",
            f"  Duplicate prompts:       {dup_prompts}",
            f"  Duplicate prompt_ids:    {dup_ids}",
            f"  Missing values:          {missing_nonzero if missing_nonzero else 'None'}",
            f"  Average word count:      {float(word_counts.mean()):.2f}",
            f"  Maximum word count:      {int(word_counts.max())}",
            f"  Minimum word count:      {int(word_counts.min())}",
            f"  Non-single-sentence IDs: {non_single if non_single else 'None'}",
            f"  Out-of-range (5-20w):    {out_of_range if out_of_range else 'None'}",
            f"  Ambiguous/review IDs:    {len(ambiguous_ids)} {ambiguous_ids}",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
