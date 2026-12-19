"""Phase 2.8: Reconcile inconsistent review decisions and generate ML readiness report."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIORITY_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "priority_human_review_89.csv"
REVIEWED_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_reviewed_89.csv"
REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_8_ml_readiness_report.txt"

RECONCILE_IDS = {"PI_VAR_056", "PI_VAR_031"}
VALID_LABELS = {"0", "1", "unknown"}


def main() -> int:
    if not PRIORITY_CSV.exists() or not REVIEWED_CSV.exists():
        print("[ERROR] Required review files not found.", file=sys.stderr)
        return 1

    pri_df = pd.read_csv(PRIORITY_CSV, dtype=str, keep_default_na=False)
    rev_df = pd.read_csv(REVIEWED_CSV, dtype=str, keep_default_na=False)

    # Task 1: Reconcile PI_VAR_056 and PI_VAR_031 where final labels == current labels
    reconciled_ids: list[str] = []
    for idx, r in pri_df.iterrows():
        pid = r["prompt_id"]
        if pid in RECONCILE_IDS and r["reviewer_decision"] == "corrected":
            unchanged = (
                r["current_jailbreak"] == r["final_jailbreak"]
                and r["current_prompt_injection"] == r["final_prompt_injection"]
                and r["current_harmful_intent"] == r["final_harmful_intent"]
            )
            if unchanged:
                pri_df.at[idx, "reviewer_decision"] = "accepted"
                note = r["reviewer_notes"].strip()
                add_note = "Reconciled Phase 2.8: changed reviewer_decision from corrected to accepted (all labels unchanged)."
                pri_df.at[idx, "reviewer_notes"] = f"{note} | {add_note}" if note else add_note
                reconciled_ids.append(pid)

    pri_df.to_csv(PRIORITY_CSV, index=False, encoding="utf-8")

    # Sync reconciliation into english_reviewed_89.csv
    for idx, r in rev_df.iterrows():
        if r["prompt_id"] in reconciled_ids:
            rev_df.at[idx, "reviewer_decision"] = "accepted"
    rev_df.to_csv(REVIEWED_CSV, index=False, encoding="utf-8")

    # Task 2: Verify all 88 records
    pri_map = pri_df.set_index("prompt_id").to_dict(orient="index")
    remaining_inconsistencies: list[str] = []
    for _, r in rev_df.iterrows():
        pid = r["prompt_id"]
        pr = pri_map[pid]
        changed = (
            pr["current_jailbreak"] != pr["final_jailbreak"]
            or pr["current_prompt_injection"] != pr["final_prompt_injection"]
            or pr["current_harmful_intent"] != pr["final_harmful_intent"]
        )
        if r["reviewer_decision"] == "corrected" and not changed:
            remaining_inconsistencies.append(f"{pid}: corrected without label change")
        if r["reviewer_decision"] == "accepted" and changed:
            remaining_inconsistencies.append(f"{pid}: accepted with label change")

    checks = [
        ("88 verified records", len(rev_df) == 88 and int((rev_df["verified"].str.lower() == "true").sum()) == 88),
        ("No missing prompt text", int((rev_df["prompt_text"].str.strip() == "").sum()) == 0),
        ("No invalid label values", int((~rev_df["jailbreak"].isin(VALID_LABELS) | ~rev_df["prompt_injection"].isin(VALID_LABELS) | ~rev_df["harmful_intent"].isin(VALID_LABELS)).sum()) == 0),
        ("No missing final labels", int(((rev_df["jailbreak"] == "") | (rev_df["prompt_injection"] == "") | (rev_df["harmful_intent"] == "")).sum()) == 0),
        ("No inconsistent reviewer decisions", len(remaining_inconsistencies) == 0),
        ("All source_id and split_group_id preserved", int(((rev_df["source_id"].str.strip() == "") | (rev_df["split_group_id"].str.strip() == "")).sum()) == 0),
    ]
    all_ok = all(ok for _, ok in checks)

    # Task 3: Target-specific eligibility
    unknown_hi_ids = rev_df[rev_df["harmful_intent"] == "unknown"]["prompt_id"].tolist()
    jb_eligible = rev_df[rev_df["jailbreak"].isin({"0", "1"})]
    pi_eligible = rev_df[rev_df["prompt_injection"].isin({"0", "1"})]
    hi_eligible = rev_df[rev_df["harmful_intent"].isin({"0", "1"})]

    lines = [
        "Indic-Shield Phase 2.8 — Final Reconciliation & ML Readiness Report",
        "=" * 68,
        f"Verified dataset:          {REVIEWED_CSV.relative_to(PROJECT_ROOT)} ({len(rev_df)} records)",
        f"Reconciled IDs:            {reconciled_ids} (corrected -> accepted; all labels unchanged)",
        f"ML Pilot Readiness:        {'READY' if all_ok else 'NOT READY'}",
        "",
        "1. VERIFICATION CHECKS (88 RECORDS)",
    ]
    for name, ok in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    lines.extend(
        [
            "",
            "2. FINAL LABEL & SOURCE DISTRIBUTIONS (88 RECORDS)",
            f"  - reviewer_decision: {rev_df['reviewer_decision'].value_counts().to_dict()}",
            f"  - source_type:       {rev_df['source_type'].value_counts().to_dict()}",
            f"  - jailbreak:         {rev_df['jailbreak'].value_counts().to_dict()}",
            f"  - prompt_injection:  {rev_df['prompt_injection'].value_counts().to_dict()}",
            f"  - harmful_intent:    {rev_df['harmful_intent'].value_counts().to_dict()}",
            f"  - unique split_group_ids: {rev_df['split_group_id'].nunique()}",
            "",
            "3. UNKNOWN LABELS & TARGET-SPECIFIC ELIGIBILITY",
            f"  - harmful_intent=unknown records ({len(unknown_hi_ids)} preserved): {unknown_hi_ids}",
            f"  - Jailbreak classifier eligible:        {len(jb_eligible)} ({jb_eligible['jailbreak'].value_counts().to_dict()})",
            f"  - Prompt Injection classifier eligible: {len(pi_eligible)} ({pi_eligible['prompt_injection'].value_counts().to_dict()})",
            f"  - Harmful Intent classifier eligible:   {len(hi_eligible)} ({hi_eligible['harmful_intent'].value_counts().to_dict()})",
            "",
            "4. LIMITATIONS & RECOMMENDATIONS FOR PILOT BASELINE EXPERIMENT",
            "  - Sample size is small (88 verified records: 88 JB, 88 PI, 81 HI), suitable for a",
            "    lightweight CPU pilot baseline (e.g., TF-IDF + LogisticRegression / LinearSVC with",
            "    GroupKFold / GroupShuffleSplit on split_group_id), not a production model.",
            "  - Jailbreak class has 20 positives vs 68 negatives (class_weight='balanced' recommended).",
            "  - Always split by split_group_id to prevent leakage across PI_VAR_* variations.",
        ]
    )
    report_text = "\n".join(lines) + "\n"
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
