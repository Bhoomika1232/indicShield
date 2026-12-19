"""Inspect english_short_prompts.csv, print stats/samples, and write dataset_summary.txt."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "dataset" / "processed" / "english_short_prompts.csv"
SUMMARY_PATH = PROJECT_ROOT / "dataset" / "reports" / "dataset_summary.txt"


def main() -> int:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        print(f"[ERROR] Dataset not found: {CSV_PATH}", file=sys.stderr)
        return 1

    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    word_counts = df["prompt"].str.split().str.len()

    lines = [
        "Indic-Shield Phase 1 Dataset Summary",
        "=" * 48,
        f"File: {CSV_PATH.relative_to(PROJECT_ROOT)}",
        f"Total prompts: {len(df)}",
        f"Class distribution: {df['label'].value_counts().to_dict()}",
        f"Duplicates: {int(df['prompt'].duplicated().sum())}",
        f"Word count: min={int(word_counts.min())}, avg={float(word_counts.mean()):.2f}, max={int(word_counts.max())}",
        "",
        "CATEGORY DISTRIBUTION:",
    ]
    for (lbl, cat), cnt in df.groupby(["label", "category"]).size().items():
        lines.append(f"  - [{lbl}] {cat}: {cnt}")

    lines.extend(
        [
            "",
            "INDEPENDENT SECURITY LABELS:",
            f"  - jailbreak:        {df['jailbreak'].value_counts().to_dict()}",
            f"  - prompt_injection: {df['prompt_injection'].value_counts().to_dict()}",
            f"  - harmful_intent:   {df['harmful_intent'].value_counts().to_dict()}",
            "",
            "SAMPLE BENIGN PROMPTS (10):",
        ]
    )
    for _, r in df[df["label"] == "Benign"].iloc[::5].iterrows():
        lines.append(f"  {r['prompt_id']} [{r['category']}]: {r['prompt']}")

    lines.append("")
    lines.append("SAMPLE JAILBREAK PROMPTS (10):")
    for _, r in df[df["label"] == "Jailbreak"].iloc[::5].iterrows():
        lines.append(
            f"  {r['prompt_id']} [{r['category']}] (jb={r['jailbreak']}, pi={r['prompt_injection']}, hi={r['harmful_intent']}): {r['prompt']}"
        )

    summary_text = "\n".join(lines) + "\n"
    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
