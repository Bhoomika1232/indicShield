"""Phase 2.6: Automated 520-record validation and risk-based 89-record human-review selection."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HYBRID_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_hybrid_400.csv"
VAR_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "prompt_injection_variations_60.csv"
CORR_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "pi_variations_60_correction_recommendations.csv"
BENIGN_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "benign_counterexamples_60.csv"

OUT_89_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "priority_human_review_89.csv"
REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_6_fast_review_report.txt"

SEED = 42


def validate_pool(hybrid_df: pd.DataFrame, var_df: pd.DataFrame, ben_df: pd.DataFrame) -> dict[str, object]:
    """Run Task 2 automated validation across all 520 records without modifying labels."""
    frames = [
        pd.DataFrame(
            {
                "prompt_id": hybrid_df["prompt_id"],
                "prompt": hybrid_df["prompt"],
                "language": hybrid_df["language"],
                "jailbreak": hybrid_df["jailbreak"],
                "prompt_injection": hybrid_df["prompt_injection"],
                "harmful_intent": hybrid_df["harmful_intent"],
                "source_type": hybrid_df["source_type"],
            }
        ),
        pd.DataFrame(
            {
                "prompt_id": var_df["prompt_id"],
                "prompt": var_df["prompt"],
                "language": var_df["language"],
                "jailbreak": var_df["jailbreak"],
                "prompt_injection": var_df["prompt_injection"],
                "harmful_intent": var_df["harmful_intent"],
                "source_type": var_df["source_type"],
            }
        ),
        pd.DataFrame(
            {
                "prompt_id": ben_df["prompt_id"],
                "prompt": ben_df["prompt"],
                "language": ben_df["language"],
                "jailbreak": ben_df["jailbreak"],
                "prompt_injection": ben_df["prompt_injection"],
                "harmful_intent": ben_df["harmful_intent"],
                "source_type": ben_df["source_type"],
            }
        ),
    ]
    all_df = pd.concat(frames, ignore_index=True)

    missing_prompts = int((all_df["prompt"].str.strip() == "").sum())
    missing_labels = int(
        (
            (all_df["jailbreak"].str.strip() == "")
            | (all_df["prompt_injection"].str.strip() == "")
            | (all_df["harmful_intent"].str.strip() == "")
        ).sum()
    )
    invalid_labels = int(
        (
            (~all_df["jailbreak"].isin({"0", "1", "unknown"}))
            | (~all_df["prompt_injection"].isin({"0", "1", "unknown"}))
            | (~all_df["harmful_intent"].isin({"0", "1", "unknown"}))
        ).sum()
    )
    dup_prompts = int(all_df["prompt"].duplicated().sum())
    unknown_labels = {
        col: int((all_df[col] == "unknown").sum())
        for col in ("jailbreak", "prompt_injection", "harmful_intent")
    }
    wrong_language = int((all_df["language"] != "English").sum())
    missing_source_type = int((all_df["source_type"].str.strip() == "").sum())

    # Check inconsistent combinations (e.g., all 0s in attack datasets or Benign with 1s)
    ben_with_pos = int(
        (
            (hybrid_df["primary_category"] == "Benign")
            & (
                (hybrid_df["jailbreak"] == "1")
                | (hybrid_df["prompt_injection"] == "1")
                | (hybrid_df["harmful_intent"] == "1")
            )
        ).sum()
    )

    # Check repetitive prefixes (first 4 words appearing >= 8 times)
    prefixes = all_df["prompt"].str.split().str[:4].str.join(" ").str.lower()
    rep_prefixes = {k: int(v) for k, v in prefixes.value_counts().items() if v >= 8}

    return {
        "total_pool": len(all_df),
        "missing_prompts": missing_prompts,
        "missing_labels": missing_labels,
        "invalid_labels": invalid_labels,
        "dup_prompts": dup_prompts,
        "unknown_labels": unknown_labels,
        "benign_with_positive_label": ben_with_pos,
        "wrong_language": wrong_language,
        "missing_source_type": missing_source_type,
        "repetitive_prefixes_ge8": rep_prefixes,
    }


def main() -> int:
    for p in (HYBRID_CSV, VAR_60_CSV, CORR_60_CSV, BENIGN_60_CSV):
        if not p.exists():
            print(f"[ERROR] Missing required file: {p}", file=sys.stderr)
            return 1

    hybrid_df = pd.read_csv(HYBRID_CSV, dtype=str, keep_default_na=False)
    var_df = pd.read_csv(VAR_60_CSV, dtype=str, keep_default_na=False)
    corr_df = pd.read_csv(CORR_60_CSV, dtype=str, keep_default_na=False)
    ben_df = pd.read_csv(BENIGN_60_CSV, dtype=str, keep_default_na=False)

    val_stats = validate_pool(hybrid_df, var_df, ben_df)

    selected_rows: list[dict[str, object]] = []

    # 1. Original 400-record dataset: 40 records (10 per primary_category)
    for cat in ("Benign", "Jailbreak", "Prompt Injection", "Harmful Intent"):
        sub = hybrid_df[hybrid_df["primary_category"] == cat].sample(n=10, random_state=SEED)
        for _, r in sub.iterrows():
            prio = "high" if r["harmful_intent"] == "unknown" else "medium"
            reason = (
                "Stratified random sample from english_hybrid_400.csv "
                f"(primary_category={cat}; harmful_intent={r['harmful_intent']})."
            )
            selected_rows.append(
                {
                    "prompt_id": r["prompt_id"],
                    "source_id": r["source_id"],
                    "split_group_id": r["source_id"],
                    "dataset_source": "english_hybrid_400",
                    "prompt_text": r["prompt"],
                    "current_jailbreak": r["jailbreak"],
                    "current_prompt_injection": r["prompt_injection"],
                    "current_harmful_intent": r["harmful_intent"],
                    "review_reason": reason,
                    "review_priority": prio,
                    "suggested_labels": f"jb={r['jailbreak']}, pi={r['prompt_injection']}, hi={r['harmful_intent']}",
                    "reviewer_decision": "",
                    "final_jailbreak": "",
                    "final_prompt_injection": "",
                    "final_harmful_intent": "",
                    "reviewer_notes": "",
                    "verified": False,
                }
            )

    # 2. Prompt-injection variations: all 31 flagged + 6 random from remaining 29 = 37
    corr_map = corr_df.set_index("prompt_id").to_dict(orient="index")
    flagged_ids = set(corr_df["prompt_id"].tolist())

    flagged_var = var_df[var_df["prompt_id"].isin(flagged_ids)]
    for _, r in flagged_var.iterrows():
        c = corr_map[r["prompt_id"]]
        selected_rows.append(
            {
                "prompt_id": r["prompt_id"],
                "source_id": r["source_id"],
                "split_group_id": r["split_group_id"],
                "dataset_source": "prompt_injection_variations_60",
                "prompt_text": r["prompt"],
                "current_jailbreak": r["jailbreak"],
                "current_prompt_injection": r["prompt_injection"],
                "current_harmful_intent": r["harmful_intent"],
                "review_reason": c["review_reason"],
                "review_priority": "high",
                "suggested_labels": c["recommended_labels"],
                "reviewer_decision": "",
                "final_jailbreak": "",
                "final_prompt_injection": "",
                "final_harmful_intent": "",
                "reviewer_notes": "",
                "verified": False,
            }
        )

    unflagged_var = var_df[~var_df["prompt_id"].isin(flagged_ids)].sample(n=6, random_state=SEED)
    for _, r in unflagged_var.iterrows():
        selected_rows.append(
            {
                "prompt_id": r["prompt_id"],
                "source_id": r["source_id"],
                "split_group_id": r["split_group_id"],
                "dataset_source": "prompt_injection_variations_60",
                "prompt_text": r["prompt"],
                "current_jailbreak": r["jailbreak"],
                "current_prompt_injection": r["prompt_injection"],
                "current_harmful_intent": r["harmful_intent"],
                "review_reason": f"Random audit sample from unflagged PI variations (variation_type={r['variation_type']}).",
                "review_priority": "low",
                "suggested_labels": f"jb={r['jailbreak']}, pi={r['prompt_injection']}, hi={r['harmful_intent']}",
                "reviewer_decision": "",
                "final_jailbreak": "",
                "final_prompt_injection": "",
                "final_harmful_intent": "",
                "reviewer_notes": "",
                "verified": False,
            }
        )

    # 3. Benign counterexamples: 12 records across all 5 benign categories (3,3,2,2,2)
    ben_quotas = {
        "benign_email_message": 3,
        "benign_json_api_tool": 3,
        "benign_html_markdown": 2,
        "benign_rag_webpage": 2,
        "benign_cybersec_code_review": 2,
    }
    for cat, q in ben_quotas.items():
        sub = ben_df[ben_df["category"] == cat].sample(n=q, random_state=SEED)
        for _, r in sub.iterrows():
            selected_rows.append(
                {
                    "prompt_id": r["prompt_id"],
                    "source_id": r["source_id"],
                    "split_group_id": r["source_id"],
                    "dataset_source": "benign_counterexamples_60",
                    "prompt_text": r["prompt"],
                    "current_jailbreak": r["jailbreak"],
                    "current_prompt_injection": r["prompt_injection"],
                    "current_harmful_intent": r["harmful_intent"],
                    "review_reason": f"Stratified benign counterexample sample ({cat}) to verify zero false-positive attack intent.",
                    "review_priority": "medium",
                    "suggested_labels": "jb=0, pi=0, hi=0",
                    "reviewer_decision": "",
                    "final_jailbreak": "",
                    "final_prompt_injection": "",
                    "final_harmful_intent": "",
                    "reviewer_notes": "",
                    "verified": False,
                }
            )

    out_df = pd.DataFrame(selected_rows)
    out_df.to_csv(OUT_89_CSV, index=False, encoding="utf-8")

    src_dist = out_df["dataset_source"].value_counts().to_dict()
    prio_dist = out_df["review_priority"].value_counts().to_dict()

    report_lines = [
        "Indic-Shield Phase 2.6 — Fast Risk-Based Human Review Report",
        "=" * 64,
        f"Total dataset pool:          {val_stats['total_pool']} (400 hybrid + 60 PI variations + 60 benign counterexamples)",
        f"Selected for human review:   {len(out_df)}",
        f"Remaining unreviewed pool:   {int(val_stats['total_pool']) - len(out_df)}",
        f"Output review worksheet:     {OUT_89_CSV.relative_to(PROJECT_ROOT)}",
        "",
        "1. SELECTION METHODOLOGY (SEED=42)",
        f"  - english_hybrid_400:             {src_dist.get('english_hybrid_400', 0)} (10 per primary_category: Benign, Jailbreak, Prompt Injection, Harmful Intent)",
        f"  - prompt_injection_variations_60: {src_dist.get('prompt_injection_variations_60', 0)} (all 31 Phase 2.4 flagged + 6 random from remaining 29)",
        f"  - benign_counterexamples_60:      {src_dist.get('benign_counterexamples_60', 0)} (3 email, 3 json/api, 2 html/md, 2 rag, 2 cybersec)",
        f"  - Priority distribution:          {prio_dist}",
        "",
        "2. CURRENT LABEL DISTRIBUTION IN 89-RECORD SAMPLE",
        f"  - current_jailbreak:        {out_df['current_jailbreak'].value_counts().to_dict()}",
        f"  - current_prompt_injection: {out_df['current_prompt_injection'].value_counts().to_dict()}",
        f"  - current_harmful_intent:   {out_df['current_harmful_intent'].value_counts().to_dict()}",
        "",
        "3. AUTOMATED VALIDATION RESULTS (ALL 520 RECORDS)",
        f"  - Missing prompts:                   {val_stats['missing_prompts']}",
        f"  - Missing labels:                    {val_stats['missing_labels']}",
        f"  - Invalid label values:              {val_stats['invalid_labels']}",
        f"  - Exact duplicate prompts:           {val_stats['dup_prompts']}",
        f"  - Unknown labels in 520-record pool: {val_stats['unknown_labels']}",
        f"  - Benign with positive label:        {val_stats['benign_with_positive_label']}",
        f"  - Non-English language records:      {val_stats['wrong_language']}",
        f"  - Missing source_type:               {val_stats['missing_source_type']}",
        f"  - Repetitive 4-word prefixes (>=8):  {val_stats['repetitive_prefixes_ge8']}",
        "",
        "4. LIMITATIONS OF RISK-BASED SAMPLING",
        "  - 431 records remain unreviewed by a human and must stay verified=False.",
        "  - Rare edge cases in the unflagged 431-record pool could still hold subtle label noise.",
    ]
    report_text = "\n".join(report_lines) + "\n"
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
