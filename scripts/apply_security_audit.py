"""Apply security_label_audit.csv recommendations to create english_short_prompts_audit_corrected.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIG_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_short_prompts.csv"
AUDIT_CSV = PROJECT_ROOT / "dataset" / "reports" / "security_label_audit.csv"
CORRECTED_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_short_prompts_audit_corrected.csv"
SUMMARY_TXT = PROJECT_ROOT / "dataset" / "reports" / "audit_correction_summary.txt"


def main() -> int:
    if not ORIG_CSV.exists() or not AUDIT_CSV.exists():
        print("[ERROR] Required input files not found.", file=sys.stderr)
        return 1

    orig_df = pd.read_csv(ORIG_CSV, dtype=str, keep_default_na=False)
    audit_df = pd.read_csv(AUDIT_CSV, dtype=str, keep_default_na=False)

    audit_map = audit_df.set_index("prompt_id").to_dict(orient="index")

    corrected_df = orig_df.copy()
    pi_changes = 0
    hi_changes = 0

    for idx, row in corrected_df.iterrows():
        pid = row["prompt_id"]
        if pid not in audit_map:
            print(f"[ERROR] Missing prompt_id in audit CSV: {pid}", file=sys.stderr)
            return 1
        rec = audit_map[pid]

        if row["prompt_injection"] == "1" and rec["suggested_prompt_injection"] == "0":
            corrected_df.at[idx, "prompt_injection"] = "0"
            pi_changes += 1

        if row["harmful_intent"] == "unknown" and rec["suggested_harmful_intent"] == "0":
            corrected_df.at[idx, "harmful_intent"] = "0"
            hi_changes += 1

    # Save separately without overwriting original CSV
    corrected_df.to_csv(CORRECTED_CSV, index=False, encoding="utf-8")

    # Reload and validate
    check_df = pd.read_csv(CORRECTED_CSV, dtype=str, keep_default_na=False)

    total = len(check_df)
    benign_cnt = int((check_df["label"] == "Benign").sum())
    jailbreak_cnt = int((check_df["label"] == "Jailbreak").sum())
    jb_0 = int((check_df["jailbreak"] == "0").sum())
    jb_1 = int((check_df["jailbreak"] == "1").sum())
    pi_0 = int((check_df["prompt_injection"] == "0").sum())
    hi_0 = int((check_df["harmful_intent"] == "0").sum())
    dup_ids = int(check_df["prompt_id"].duplicated().sum())
    dup_prompts = int(check_df["prompt"].duplicated().sum())
    missing_vals = sum(int((check_df[c].str.strip() == "").sum()) for c in check_df.columns)
    texts_unchanged = (check_df["prompt"].equals(orig_df["prompt"])) and (
        check_df["original_prompt"].equals(orig_df["original_prompt"])
    )
    verified_all_false = int((check_df["verified"].str.lower() == "false").sum()) == 100

    checks = [
        ("Exactly 100 records", total == 100),
        ("50 Benign and 50 Jailbreak", benign_cnt == 50 and jailbreak_cnt == 50),
        ("50 jailbreak=0 and 50 jailbreak=1", jb_0 == 50 and jb_1 == 50),
        ("prompt_injection=0 for all 100 examples", pi_0 == 100),
        ("harmful_intent=0 for all 100 examples", hi_0 == 100),
        ("No duplicate IDs or prompts", dup_ids == 0 and dup_prompts == 0),
        ("No missing values", missing_vals == 0),
        ("All original prompt texts unchanged", texts_unchanged),
        ("verified=False preserved for all 100 records", verified_all_false),
    ]
    all_passed = all(ok for _, ok in checks)

    lines = [
        "Indic-Shield Phase 1 — Audit Correction Summary",
        "=" * 54,
        f"Original CSV (unmodified):  {ORIG_CSV.relative_to(PROJECT_ROOT)}",
        f"Corrected CSV:              {CORRECTED_CSV.relative_to(PROJECT_ROOT)}",
        f"Overall Validation Status:  {'PASSED' if all_passed else 'FAILED'}",
        "",
        "CHANGES APPLIED:",
        f"  prompt_injection (1 -> 0):      {pi_changes}",
        f"  harmful_intent (unknown -> 0):  {hi_changes}",
        f"  Total label fields updated:     {pi_changes + hi_changes}",
        "",
        "FINAL LABEL DISTRIBUTION:",
        f"  Primary label:    {check_df['label'].value_counts().to_dict()}",
        f"  jailbreak:        {check_df['jailbreak'].value_counts().to_dict()}",
        f"  prompt_injection: {check_df['prompt_injection'].value_counts().to_dict()}",
        f"  harmful_intent:   {check_df['harmful_intent'].value_counts().to_dict()}",
        f"  verified:         {check_df['verified'].value_counts().to_dict()}",
        "",
        "VALIDATION CHECKS:",
    ]
    for name, ok in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    summary_text = "\n".join(lines) + "\n"
    SUMMARY_TXT.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
