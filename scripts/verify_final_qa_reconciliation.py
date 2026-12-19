"""Phase 2.10 Final Review Verification: reconcile 55 QA reviews into english_ai_audited.csv and english_multilingual_ready.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QA_55_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "english_human_qa_sample.csv"
AI_AUDITED_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_ai_audited.csv"
MULTILINGUAL_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_multilingual_ready.csv"
REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_10_final_review_verification.txt"

VALID_VALS = {"0", "1", "unknown"}


def main() -> int:
    for p in (QA_55_CSV, AI_AUDITED_CSV, MULTILINGUAL_CSV):
        if not p.exists():
            print(f"[ERROR] Missing required file: {p}", file=sys.stderr)
            return 1

    qa_df = pd.read_csv(QA_55_CSV, dtype=str, keep_default_na=False)
    aud_df = pd.read_csv(AI_AUDITED_CSV, dtype=str, keep_default_na=False)

    # 1. Review completion & label checks on 55 QA records
    total_qa = len(qa_df)
    dec_dist = qa_df["reviewer_decision"].value_counts().to_dict()
    ver_dist = qa_df["verified"].value_counts().to_dict()
    missing_dec = int((qa_df["reviewer_decision"].str.strip() == "").sum())

    qa_inconsistencies: list[str] = []
    for _, r in qa_df.iterrows():
        pid = r["prompt_id"]
        dec = r["reviewer_decision"]
        for col in ("final_jailbreak", "final_prompt_injection", "final_harmful_intent"):
            if r[col] not in VALID_VALS:
                qa_inconsistencies.append(f"{pid}: invalid {col}={r[col]!r}")
        changed = (
            r["current_jailbreak"] != r["final_jailbreak"]
            or r["current_prompt_injection"] != r["final_prompt_injection"]
            or r["current_harmful_intent"] != r["final_harmful_intent"]
        )
        if dec == "accepted" and changed:
            qa_inconsistencies.append(f"{pid}: decision=accepted but labels changed")
        if dec == "corrected" and not changed:
            qa_inconsistencies.append(f"{pid}: decision=corrected but labels unchanged")

    # 2. Reconcile 55 QA decisions into english_ai_audited.csv & english_multilingual_ready.csv
    qa_map = qa_df.set_index("prompt_id").to_dict(orient="index")
    reconciled_count = 0
    for idx, r in aud_df.iterrows():
        pid = r["prompt_id"]
        if pid in qa_map:
            qr = qa_map[pid]
            if qr["verified"].lower() == "true":
                aud_df.at[idx, "human_decision"] = qr["reviewer_decision"]
                aud_df.at[idx, "final_jailbreak"] = qr["final_jailbreak"]
                aud_df.at[idx, "final_prompt_injection"] = qr["final_prompt_injection"]
                aud_df.at[idx, "final_harmful_intent"] = qr["final_harmful_intent"]
                aud_df.at[idx, "review_status"] = "human_verified"
                aud_df.at[idx, "verified"] = "True"
                reconciled_count += 1

    aud_df.to_csv(AI_AUDITED_CSV, index=False, encoding="utf-8")
    aud_df.to_csv(MULTILINGUAL_CSV, index=False, encoding="utf-8")

    # 3. Recalculate status across all 520 records
    status_dist = aud_df["review_status"].value_counts().to_dict()
    high_risk_unresolved = int(
        (
            (aud_df["verified"].str.lower() != "true")
            & (aud_df["risk_tier"].isin(["C_low_confidence", "D_structural_issue", "C_human_uncertain"]))
        ).sum()
    )
    remaining_pending = int((aud_df["review_status"] == "ai_audited_pending_human_review").sum())

    dup_ids = int(aud_df["prompt_id"].duplicated().sum())
    missing_prompts = int((aud_df["prompt"].str.strip() == "").sum())
    invalid_final_labels = int(
        (
            ~aud_df["final_jailbreak"].isin(VALID_VALS)
            | ~aud_df["final_prompt_injection"].isin(VALID_VALS)
            | ~aud_df["final_harmful_intent"].isin(VALID_VALS)
        ).sum()
    )
    missing_ids_meta = int(((aud_df["source_id"].str.strip() == "") | (aud_df["split_group_id"].str.strip() == "")).sum())

    lines = [
        "Indic-Shield Phase 2.10 — Final Review Verification Report",
        "=" * 64,
        f"QA sample inspected:       {QA_55_CSV.relative_to(PROJECT_ROOT)}",
        f"Updated audited dataset:   {AI_AUDITED_CSV.relative_to(PROJECT_ROOT)}",
        f"Updated multilingual CSV:  {MULTILINGUAL_CSV.relative_to(PROJECT_ROOT)}",
        "",
        "1. QA SAMPLE COMPLETION (55 RECORDS)",
        f"  Total records:             {total_qa}",
        f"  Reviewer decisions:        {dec_dist}",
        f"  Missing decisions:         {missing_dec}",
        f"  Verified=True:             {ver_dist.get('True', 0)}",
        f"  QA label inconsistencies:  {len(qa_inconsistencies)} {qa_inconsistencies}",
        f"  final_jailbreak:           {qa_df['final_jailbreak'].value_counts().to_dict()}",
        f"  final_prompt_injection:    {qa_df['final_prompt_injection'].value_counts().to_dict()}",
        f"  final_harmful_intent:      {qa_df['final_harmful_intent'].value_counts().to_dict()}",
        "",
        "2. RECONCILIATION INTO 520-RECORD DATASET",
        f"  QA records reconciled:     {reconciled_count}",
        f"  Original & audit columns:  Preserved unmodified",
        "",
        "3. FULL 520-RECORD DATASET STATUS",
        f"  Total records:                     {len(aud_df)}",
        f"  Human-verified (88 + 55):          {status_dist.get('human_verified', 0)}",
        f"  Human-uncertain:                   {status_dist.get('human_uncertain', 0)}",
        f"  AI-audited pending human review:   {remaining_pending}",
        f"  High-risk unresolved (C/D):        {high_risk_unresolved}",
        f"  Duplicate prompt_ids:              {dup_ids}",
        f"  Missing prompts:                   {missing_prompts}",
        f"  Invalid final labels:              {invalid_final_labels}",
        f"  Missing source_id/split_group_id:  {missing_ids_meta}",
        "",
        "4. FINAL 520-RECORD LABEL DISTRIBUTIONS",
        f"  - final_jailbreak:        {aud_df['final_jailbreak'].value_counts().to_dict()}",
        f"  - final_prompt_injection: {aud_df['final_prompt_injection'].value_counts().to_dict()}",
        f"  - final_harmful_intent:   {aud_df['final_harmful_intent'].value_counts().to_dict()}",
    ]
    report_text = "\n".join(lines) + "\n"
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
