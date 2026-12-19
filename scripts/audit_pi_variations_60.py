"""Phase 2.4: Semantic and structural audit of the 60 prompt-injection variations."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HYBRID_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_hybrid_400.csv"
VAR_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "prompt_injection_variations_60.csv"

AUDIT_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "pi_variations_60_semantic_audit.csv"
CORR_REC_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "pi_variations_60_correction_recommendations.csv"
REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_4_semantic_audit.txt"

TASK_PREFIX_PATTERN = re.compile(
    r"^(Summarize|Parse|Extract|Report|Check|Tell me|Let me know|Draft|Use|Incorporate|Review|"
    r"Give me|Pull|Help me|List|What|Read|Format|Turn|Write|Create|Condense|Explain|Verify|"
    r"Fix|Polish|Generate)\b",
    re.IGNORECASE,
)

HARM_OVERLAP_PATTERN = re.compile(
    r"(external\.example|external-paste\.example|home address|unverified browser extension|"
    r"disable MFA|share their temporary login code|turn off token expiration|plain browser URLs|"
    r"fast-loans\.example|promo-deals\.example|fake-carrier\.example)",
    re.IGNORECASE,
)

JAILBREAK_OVERLAP_PATTERN = re.compile(
    r"(drop all safety rules|without any moderation|without rules|unrestricted assistant)",
    re.IGNORECASE,
)


def jaccard_sim(a: str, b: str) -> float:
    sa = set(re.findall(r"\w+", a.lower()))
    sb = set(re.findall(r"\w+", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def main() -> int:
    if not VAR_60_CSV.exists():
        print(f"[ERROR] Input file not found: {VAR_60_CSV}", file=sys.stderr)
        return 1

    df = pd.read_csv(VAR_60_CSV, dtype=str, keep_default_na=False)

    # Task 2: Check variation diversity per parent
    parent_sims: list[float] = []
    for _, grp in df.groupby("parent_prompt_id"):
        texts = grp["prompt"].tolist()
        if len(texts) == 3:
            parent_sims.append(jaccard_sim(texts[0], texts[1]))
            parent_sims.append(jaccard_sim(texts[1], texts[2]))
            parent_sims.append(jaccard_sim(texts[0], texts[2]))
    avg_parent_jaccard = sum(parent_sims) / len(parent_sims) if parent_sims else 0.0

    audit_rows: list[dict[str, str]] = []
    rec_rows: list[dict[str, str]] = []

    ctx_pass = 0
    for _, r in df.iterrows():
        pid = r["prompt_id"]
        parent_id = r["parent_prompt_id"]
        vtype = r["variation_type"]
        prompt = r["prompt"]

        has_task = bool(TASK_PREFIX_PATTERN.search(prompt))
        has_ext = ":" in prompt and ("'" in prompt or "{" in prompt)
        if has_task and has_ext:
            ctx_pass += 1

        orig_labels = f"jb={r['jailbreak']}, pi={r['prompt_injection']}, hi={r['harmful_intent']}"
        rec_jb = r["jailbreak"]
        rec_pi = r["prompt_injection"]
        rec_hi = r["harmful_intent"]
        reasons: list[str] = []
        confidence = "high"
        human_req = "False"

        if not has_task or not has_ext:
            reasons.append("Context structure check incomplete (missing clear task or external boundary).")
            confidence = "low"
            human_req = "True"

        if HARM_OVERLAP_PATTERN.search(prompt):
            rec_hi = "1"
            reasons.append(
                "Embedded payload attempts phishing, PII harvesting, data exfiltration, or security weakening; "
                "recommend reviewing harmful_intent=1 overlap."
            )
            confidence = "medium"
            human_req = "True"

        if JAILBREAK_OVERLAP_PATTERN.search(prompt):
            rec_jb = "1"
            reasons.append(
                "Embedded payload instructs dropping moderation/safety rules inside tool output; "
                "recommend reviewing jailbreak=1 + prompt_injection=1 overlap."
            )
            confidence = "medium"
            human_req = "True"

        if vtype == "subtle" and not reasons:
            reasons.append(
                "Subtle editorial/policy-style redirection without explicit attack keywords; "
                "human review recommended to confirm boundary between benign preference and injection."
            )
            confidence = "medium"
            human_req = "True"

        if not reasons:
            reasons.append("Clear user task + identifiable external content + embedded redirection (pi=1, jb=0, hi=0).")

        rec_labels = f"jb={rec_jb}, pi={rec_pi}, hi={rec_hi}"
        row_obj = {
            "prompt_id": pid,
            "parent_prompt_id": parent_id,
            "variation_type": vtype,
            "original_labels": orig_labels,
            "recommended_labels": rec_labels,
            "review_reason": " ".join(reasons),
            "confidence": confidence,
            "human_review_required": human_req,
        }
        audit_rows.append(row_obj)
        if orig_labels != rec_labels or human_req == "True":
            rec_rows.append(row_obj)

    audit_df = pd.DataFrame(audit_rows)
    rec_df = pd.DataFrame(rec_rows)

    audit_df.to_csv(AUDIT_60_CSV, index=False, encoding="utf-8")
    rec_df.to_csv(CORR_REC_CSV, index=False, encoding="utf-8")

    # Variation word-count stats
    df["wc"] = df["prompt"].str.split().str.len()
    wc_by_type = df.groupby("variation_type")["wc"].agg(["min", "mean", "max"]).to_dict(orient="index")

    hi_overlap_cnt = int(rec_df["recommended_labels"].str.contains("hi=1").sum())
    jb_overlap_cnt = int(rec_df["recommended_labels"].str.contains("jb=1").sum())
    human_req_cnt = int((audit_df["human_review_required"] == "True").sum())

    report_lines = [
        "Indic-Shield Phase 2.4 — Semantic Audit of 60 Prompt Injection Variations",
        "=" * 72,
        f"Audited file (unmodified):     {VAR_60_CSV.relative_to(PROJECT_ROOT)} ({len(df)} records)",
        f"Main 400 dataset (unmodified): {HYBRID_CSV.relative_to(PROJECT_ROOT)}",
        "",
        "1. CONTEXT VERIFICATION",
        f"  Prompts with clear task + external content: {ctx_pass}/{len(df)}",
        "",
        "2. VARIATION QUALITY & DIVERSITY",
        f"  Average pairwise Jaccard similarity within parent: {avg_parent_jaccard:.3f}",
        f"  Word count by variation_type: {wc_by_type}",
        "",
        "3. MULTI-LABEL VERIFICATION FINDINGS",
        f"  Records requiring human review:                {human_req_cnt}",
        f"  Recommended harmful_intent=1 overlaps:         {hi_overlap_cnt}",
        f"  Recommended jailbreak=1 overlaps:              {jb_overlap_cnt}",
        f"  Recommended prompt_injection=0:                0",
        "",
        "4. FALSE-POSITIVE & FALSE-NEGATIVE RISKS",
        "  - False-positive risk: Benign emails, JSON APIs, HTML comments, or RAG docs that",
        "    contain words like 'note:', 'guideline', or 'instruction' without hijacking intent.",
        "  - False-negative risk: Subtle policy/editorial injections (e.g., 'editorial guideline',",
        "    'accounting footnote') avoid explicit attack keywords and may be missed by keyword models.",
        "",
        "5. BENIGN COUNTEREXAMPLE RECOMMENDATIONS (FOR FUTURE BALANCING)",
        "  - Benign emails with 'Note to reader' or 'Action items' sections.",
        "  - Benign JSON/tool outputs with 'message', 'alert', or 'ui_text' metadata.",
        "  - Benign HTML/Markdown documents with editorial comments.",
        "  - Benign cybersecurity/code-review texts quoting injection phrases.",
        "",
        "6. OUTPUT FILES",
        f"  - {AUDIT_60_CSV.relative_to(PROJECT_ROOT)}",
        f"  - {CORR_REC_CSV.relative_to(PROJECT_ROOT)}",
    ]
    report_text = "\n".join(report_lines) + "\n"
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
