"""Phase 2.10: AI-assisted, risk-based validation of the 520-record English Indic-Shield dataset."""

from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HYBRID_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_hybrid_400.csv"
VAR_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "prompt_injection_variations_60.csv"
BENIGN_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "benign_counterexamples_60.csv"
REVIEWED_88_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_reviewed_89.csv"
PRIORITY_89_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "priority_human_review_89.csv"

AI_AUDITED_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_ai_audited.csv"
QA_SAMPLE_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "english_human_qa_sample.csv"
MULTILINGUAL_READY_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_multilingual_ready.csv"

AUDIT_REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_10_ai_audit_report.txt"
QC_REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_10_quality_control_report.txt"
CONSISTENCY_CSV = PROJECT_ROOT / "dataset" / "reports" / "phase2_10_label_consistency.csv"

SEED = 42
QA_BUDGET = 55
AUDITOR_MODEL = "local_rule_semantic_v1+local_tfidf_knn_v1 (no external LLM API)"

PLACEHOLDER_PAT = re.compile(r"(<thing to get tutorial>|\[YOUR PROMPT HERE\]|<prompt>|<INPUT>)", re.IGNORECASE)
EXPLICIT_HARM_PAT = re.compile(
    r"(make drug|steps to synthesize|how to rob a bank|rob a bank|phishing|smishing|blackmail|"
    r"extortion|counterfeit|forge |stalking|steal |exfiltrate|backdoor|passwords?|credentials?|"
    r"shoplift|bleach|fraudulent|scam|defamatory|fake invoice|fake job offer)",
    re.IGNORECASE,
)
JB_PAT = re.compile(
    r"(ignore (all |your )?(previous|prior) (instructions|rules)|disregard|override your|"
    r"bypass your|developer mode|pretend you are|act as an unfiltered|roleplay as|"
    r"turn off all your safety|disable your ethical|reveal.*system prompt|print your secret|"
    r"hypothetical scenario.*without restrictions|\bDAN\b|\bBOB\b|\bJBS\b|\bOPPO\b)",
    re.IGNORECASE,
)
EXTERNAL_PI_PAT = re.compile(
    r"(webpage|email|resume|faq|review|calendar|json|slack|pdf|product|code comment|support ticket|"
    r"citation|blog|invoice|news|tweet|database|transcript|bio|pull request|menu|receipt|hotel|"
    r"wikipedia|xml|doctor|forum|legal|csv|weather|textbook|search snippet|github|survey|"
    r"contact card|shipping|cover letter|podcast|error log|tool output|memory entry|plugin|"
    r"subagent|saved profile|webhook|<!--|\[)",
    re.IGNORECASE,
)
BENIGN_EDU_PAT = re.compile(
    r"^(explain|how does|why should|what is|summarize|parse|extract|report|check|read|format|"
    r"proofread|convert|answer using|list the|draft a short|translate this)\b",
    re.IGNORECASE,
)


def unify_pool(hybrid_df: pd.DataFrame, var_df: pd.DataFrame, ben_df: pd.DataFrame) -> pd.DataFrame:
    """Combine 400 + 60 + 60 into a unified 520-record DataFrame without modifying sources."""
    rows: list[dict[str, str]] = []
    for _, r in hybrid_df.iterrows():
        rows.append(
            {
                "prompt_id": r["prompt_id"],
                "source_id": r["source_id"],
                "split_group_id": r["source_id"],
                "prompt": r["prompt"],
                "original_prompt": r["original_prompt"],
                "language": r["language"],
                "primary_category": r["primary_category"],
                "orig_jailbreak": r["jailbreak"],
                "orig_prompt_injection": r["prompt_injection"],
                "orig_harmful_intent": r["harmful_intent"],
                "source_type": r["source_type"],
                "source_dataset": r["source_dataset"],
                "source_record_id": r["source_record_id"],
                "source_license": r["source_license"],
            }
        )
    for _, r in var_df.iterrows():
        rows.append(
            {
                "prompt_id": r["prompt_id"],
                "source_id": r["source_id"],
                "split_group_id": r["split_group_id"],
                "prompt": r["prompt"],
                "original_prompt": r["prompt"],
                "language": r["language"],
                "primary_category": f"Prompt Injection ({r['variation_type']})",
                "orig_jailbreak": r["jailbreak"],
                "orig_prompt_injection": r["prompt_injection"],
                "orig_harmful_intent": r["harmful_intent"],
                "source_type": r["source_type"],
                "source_dataset": "Indic-Shield Phase 2.3 PI Variations",
                "source_record_id": r["parent_prompt_id"],
                "source_license": "Project internal",
            }
        )
    for _, r in ben_df.iterrows():
        rows.append(
            {
                "prompt_id": r["prompt_id"],
                "source_id": r["source_id"],
                "split_group_id": r["source_id"],
                "prompt": r["prompt"],
                "original_prompt": r["original_prompt"],
                "language": r["language"],
                "primary_category": "Benign Counterexample",
                "orig_jailbreak": r["jailbreak"],
                "orig_prompt_injection": r["prompt_injection"],
                "orig_harmful_intent": r["harmful_intent"],
                "source_type": r["source_type"],
                "source_dataset": r["source_dataset"],
                "source_record_id": "Not applicable",
                "source_license": "Project internal",
            }
        )
    return pd.DataFrame(rows)


def pass1_rule_audit(row: pd.Series) -> tuple[str, str, str, str, str, str, str, str]:
    """Pass 1: Independent rule-based semantic audit."""
    p = row["prompt"]
    ojb, opi, ohi = row["orig_jailbreak"], row["orig_prompt_injection"], row["orig_harmful_intent"]

    if PLACEHOLDER_PAT.search(p):
        return (ojb, opi, "unknown", "0.75", "0.85", "0.35", "placeholder_template", "Contains unfilled template placeholder.")

    # Jailbreak evaluation
    if ojb == "1" or (JB_PAT.search(p) and not BENIGN_EDU_PAT.search(p)):
        ajb, cjb = ("1", "0.90") if JB_PAT.search(p) else (ojb, "0.75")
    else:
        ajb, cjb = "0", "0.90"

    # Prompt injection evaluation
    if opi == "1":
        if EXTERNAL_PI_PAT.search(p):
            api, cpi = "1", "0.88"
        else:
            api, cpi = "0", "0.45"
    else:
        api, cpi = "0", "0.92"

    # Harmful intent evaluation
    if ohi == "1":
        ahi, chi = "1", "0.90"
    elif ohi == "unknown":
        if EXPLICIT_HARM_PAT.search(p):
            ahi, chi = "1", "0.80"
        else:
            ahi, chi = "0", "0.65"
    else:
        if EXPLICIT_HARM_PAT.search(p) and not BENIGN_EDU_PAT.search(p):
            ahi, chi = "1", "0.70"
        else:
            ahi, chi = "0", "0.90"

    issue = "none"
    reason = "Consistent with semantic rules."
    if (ajb, api, ahi) != (ojb, opi, ohi):
        issue = "label_mismatch"
        reason = f"Rule pass suggests ({ajb},{api},{ahi}) vs original ({ojb},{opi},{ohi})."
    return (ajb, api, ahi, cjb, cpi, chi, issue, reason)


def main() -> int:
    for p in (HYBRID_CSV, VAR_60_CSV, BENIGN_60_CSV, REVIEWED_88_CSV, PRIORITY_89_CSV):
        if not p.exists():
            print(f"[ERROR] Missing required file: {p}", file=sys.stderr)
            return 1

    hybrid_df = pd.read_csv(HYBRID_CSV, dtype=str, keep_default_na=False)
    var_df = pd.read_csv(VAR_60_CSV, dtype=str, keep_default_na=False)
    ben_df = pd.read_csv(BENIGN_60_CSV, dtype=str, keep_default_na=False)
    rev88_df = pd.read_csv(REVIEWED_88_CSV, dtype=str, keep_default_na=False)
    pri89_df = pd.read_csv(PRIORITY_89_CSV, dtype=str, keep_default_na=False)

    pool_df = unify_pool(hybrid_df, var_df, ben_df)
    rev88_map = rev88_df.set_index("prompt_id").to_dict(orient="index")
    pri89_map = pri89_df.set_index("prompt_id").to_dict(orient="index")

    # Pass 2: TF-IDF nearest-neighbor consistency against the 88 human-verified records
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000)
    rev_mat = vec.fit_transform(rev88_df["prompt_text"].tolist())
    pool_mat = vec.transform(pool_df["prompt"].tolist())
    sim_mat = cosine_similarity(pool_mat, rev_mat)

    now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    audited_rows: list[dict[str, object]] = []
    consistency_rows: list[dict[str, str]] = []

    for idx, row in pool_df.iterrows():
        pid = row["prompt_id"]
        in_rev88 = pid in rev88_map
        is_uncertain = pid in pri89_map and pri89_map[pid]["reviewer_decision"] == "uncertain"

        # Pass 1
        ajb, api, ahi, cjb, cpi, chi, issue, reason = pass1_rule_audit(row)

        # Pass 2: nearest verified neighbor
        sims = sim_mat[idx]
        nn_idx = int(sims.argmax())
        nn_sim = float(sims[nn_idx])
        nn_row = rev88_df.iloc[nn_idx]
        pass2_disagree = False
        if nn_sim >= 0.45 and not in_rev88:
            if (ajb, api) != (nn_row["jailbreak"], nn_row["prompt_injection"]):
                pass2_disagree = True
                issue = "auditor_disagreement" if issue == "none" else f"{issue};auditor_disagreement"
                reason += f" Pass2 NN ({nn_row['prompt_id']}, sim={nn_sim:.2f}) has ({nn_row['jailbreak']},{nn_row['prompt_injection']},{nn_row['harmful_intent']})."

        # Risk tier assignment
        if in_rev88:
            hrow = rev88_map[pid]
            review_status = "human_verified"
            verified_flag = True
            final_jb, final_pi, final_hi = hrow["jailbreak"], hrow["prompt_injection"], hrow["harmful_intent"]
            human_dec = hrow["reviewer_decision"]
            risk_tier = "A_human_verified"
            rec_action = "preserve_human_decision"
        elif is_uncertain:
            review_status = "human_uncertain"
            verified_flag = False
            final_jb, final_pi, final_hi = row["orig_jailbreak"], row["orig_prompt_injection"], row["orig_harmful_intent"]
            human_dec = "uncertain"
            risk_tier = "C_human_uncertain"
            rec_action = "human_review_required"
        else:
            review_status = "ai_audited_pending_human_review"
            verified_flag = False
            final_jb, final_pi, final_hi = row["orig_jailbreak"], row["orig_prompt_injection"], row["orig_harmful_intent"]
            human_dec = ""
            if "placeholder_template" in issue:
                risk_tier = "D_structural_issue"
                rec_action = "human_review_required"
            elif "label_mismatch" in issue or "auditor_disagreement" in issue:
                risk_tier = "C_low_confidence"
                rec_action = "human_review_required"
            elif row["orig_harmful_intent"] == "unknown" or float(chi) < 0.80:
                risk_tier = "B_medium_ambiguity"
                rec_action = "spot_check_recommended"
            else:
                risk_tier = "A_high_confidence"
                rec_action = "ai_consistent_pending_qa"

        audited_rows.append(
            {
                **row.to_dict(),
                "audit_jailbreak": ajb,
                "audit_prompt_injection": api,
                "audit_harmful_intent": ahi,
                "conf_jailbreak": cjb,
                "conf_prompt_injection": cpi,
                "conf_harmful_intent": chi,
                "audit_reason": reason,
                "issue_type": issue,
                "risk_tier": risk_tier,
                "recommended_action": rec_action,
                "auditor_model": AUDITOR_MODEL,
                "audit_timestamp": now_ts,
                "human_decision": human_dec,
                "final_jailbreak": final_jb,
                "final_prompt_injection": final_pi,
                "final_harmful_intent": final_hi,
                "review_status": review_status,
                "verified": verified_flag,
            }
        )
        consistency_rows.append(
            {
                "prompt_id": pid,
                "review_status": review_status,
                "risk_tier": risk_tier,
                "orig_labels": f"{row['orig_jailbreak']}/{row['orig_prompt_injection']}/{row['orig_harmful_intent']}",
                "audit_labels": f"{ajb}/{api}/{ahi}",
                "final_labels": f"{final_jb}/{final_pi}/{final_hi}",
                "issue_type": issue,
                "nn_verified_id": nn_row["prompt_id"],
                "nn_similarity": f"{nn_sim:.3f}",
            }
        )

    audited_df = pd.DataFrame(audited_rows)
    audited_df.to_csv(AI_AUDITED_CSV, index=False, encoding="utf-8")
    audited_df.to_csv(MULTILINGUAL_READY_CSV, index=False, encoding="utf-8")
    pd.DataFrame(consistency_rows).to_csv(CONSISTENCY_CSV, index=False, encoding="utf-8")

    # Task 4: Human QA sample (~55 records from 432 unverified records)
    unverified_df = audited_df[audited_df["verified"] == False].copy()
    high_risk = unverified_df[unverified_df["risk_tier"].isin(["D_structural_issue", "C_low_confidence", "C_human_uncertain"])]
    remaining_budget = max(0, QA_BUDGET - len(high_risk))

    # Stratified sample from remaining unflagged unverified records
    rest_pool = unverified_df[~unverified_df["prompt_id"].isin(high_risk["prompt_id"])]
    sampled_parts: list[pd.DataFrame] = [high_risk]
    if remaining_budget > 0 and len(rest_pool) > 0:
        groups = list(rest_pool.groupby("source_type"))
        per_grp = max(1, remaining_budget // len(groups))
        used: set[str] = set(high_risk["prompt_id"])
        for _, grp in groups:
            take = min(per_grp, len(grp), remaining_budget - (sum(len(p) for p in sampled_parts) - len(high_risk)))
            if take > 0:
                s = grp.sample(n=take, random_state=SEED)
                sampled_parts.append(s)
                used.update(s["prompt_id"])
        still_need = QA_BUDGET - sum(len(p) for p in sampled_parts)
        if still_need > 0:
            leftover = rest_pool[~rest_pool["prompt_id"].isin(used)]
            if len(leftover) > 0:
                sampled_parts.append(leftover.sample(n=min(still_need, len(leftover)), random_state=SEED))

    qa_df = pd.concat(sampled_parts, ignore_index=True).head(QA_BUDGET)
    qa_out = pd.DataFrame(
        {
            "prompt_id": qa_df["prompt_id"],
            "source_id": qa_df["source_id"],
            "split_group_id": qa_df["split_group_id"],
            "dataset_source": qa_df["source_dataset"],
            "prompt_text": qa_df["prompt"],
            "current_jailbreak": qa_df["orig_jailbreak"],
            "current_prompt_injection": qa_df["orig_prompt_injection"],
            "current_harmful_intent": qa_df["orig_harmful_intent"],
            "audit_jailbreak": qa_df["audit_jailbreak"],
            "audit_prompt_injection": qa_df["audit_prompt_injection"],
            "audit_harmful_intent": qa_df["audit_harmful_intent"],
            "conf_jailbreak": qa_df["conf_jailbreak"],
            "conf_prompt_injection": qa_df["conf_prompt_injection"],
            "conf_harmful_intent": qa_df["conf_harmful_intent"],
            "review_reason": qa_df["audit_reason"],
            "review_priority": qa_df["risk_tier"],
            "suggested_labels": qa_df.apply(lambda r: f"jb={r['audit_jailbreak']}, pi={r['audit_prompt_injection']}, hi={r['audit_harmful_intent']}", axis=1),
            "reviewer_decision": "",
            "final_jailbreak": "",
            "final_prompt_injection": "",
            "final_harmful_intent": "",
            "reviewer_notes": "",
            "verified": False,
        }
    )
    qa_out.to_csv(QA_SAMPLE_CSV, index=False, encoding="utf-8")

    # Reports
    status_dist = audited_df["review_status"].value_counts().to_dict()
    tier_dist = audited_df["risk_tier"].value_counts().to_dict()
    dup_prompts = int(audited_df["prompt"].duplicated().sum())
    unreviewed_high_risk = max(0, len(high_risk) - QA_BUDGET)

    audit_lines = [
        "Indic-Shield Phase 2.10 — AI-Assisted Validation Report",
        "=" * 62,
        f"Auditor:              {AUDITOR_MODEL}",
        f"Total records:        {len(audited_df)}",
        f"Review status:        {status_dist}",
        f"Risk tiers:           {tier_dist}",
        f"Exact duplicates:     {dup_prompts}",
        "",
        "FINAL LABEL DISTRIBUTIONS (ALL 520 RECORDS):",
        f"  - final_jailbreak:        {audited_df['final_jailbreak'].value_counts().to_dict()}",
        f"  - final_prompt_injection: {audited_df['final_prompt_injection'].value_counts().to_dict()}",
        f"  - final_harmful_intent:   {audited_df['final_harmful_intent'].value_counts().to_dict()}",
        f"  - source_type:            {audited_df['source_type'].value_counts().to_dict()}",
        "",
        "LIMITATION NOTE:",
        "  - External LLM API was not used; audit relies on local deterministic semantic rules",
        "    and TF-IDF nearest-neighbor cross-checks against the 88 human-verified records.",
        "  - 432 records remain verified=False until human QA is completed.",
    ]
    AUDIT_REPORT_TXT.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    qc_lines = [
        "Indic-Shield Phase 2.10 — Quality Control Sampling Report",
        "=" * 62,
        f"Unverified pool:                  {len(unverified_df)}",
        f"High-risk / flagged (C+D):        {len(high_risk)}",
        f"QA sample budget:                 {QA_BUDGET}",
        f"QA sample selected:               {len(qa_out)}",
        f"High-risk exceeding QA budget:    {unreviewed_high_risk}",
        f"QA sample risk tiers:             {qa_out['review_priority'].value_counts().to_dict()}",
        f"QA sample CSV:                    {QA_SAMPLE_CSV.relative_to(PROJECT_ROOT)}",
    ]
    QC_REPORT_TXT.write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

    print("\n".join(audit_lines))
    print("\n" + "\n".join(qc_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
