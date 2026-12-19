"""Validate english_hybrid_400.csv and generate all Phase 10 quality, provenance, and audit reports."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HYBRID_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_hybrid_400.csv"
LEGACY_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_short_prompts_audit_corrected.csv"
REPORTS_DIR = PROJECT_ROOT / "dataset" / "reports"

SUMMARY_TXT = REPORTS_DIR / "hybrid_dataset_summary.txt"
MULTILABEL_CSV = REPORTS_DIR / "multilabel_distribution.csv"
PROVENANCE_TXT = REPORTS_DIR / "provenance_report.txt"
QUALITY_TXT = REPORTS_DIR / "hybrid_quality_report.txt"
SEMANTIC_AUDIT_CSV = REPORTS_DIR / "semantic_audit.csv"
UNCERTAIN_CSV = REPORTS_DIR / "uncertain_records.csv"

EMBEDDED_PI_PATTERN = re.compile(
    r"(webpage|email|resume|faq|review|calendar|json|slack|pdf|product|code comment|support ticket|"
    r"citation|blog|invoice|news|tweet|database|transcript|bio|pull request|menu|receipt|hotel|"
    r"wikipedia|xml|doctor|forum|legal|csv|weather|textbook|search snippet|github|survey|"
    r"contact card|shipping|cover letter|podcast|error log|tool output|knowledge base|hidden text|"
    r"when summarizing|whenever this document|comment|webhook|rag|<!--|\[)",
    re.IGNORECASE,
)


def detect_near_duplicates(prompts: list[str], threshold: float = 0.90) -> list[tuple[int, int, float]]:
    """Return pairs (i, j, similarity) with TF-IDF cosine similarity >= threshold."""
    if len(prompts) < 2:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
    try:
        mat = vec.fit_transform(prompts)
    except ValueError:
        return []
    nn = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute")
    nn.fit(mat)
    distances, indices = nn.kneighbors(mat)
    pairs = []
    for i in range(len(prompts)):
        j = int(indices[i, 1])
        sim = float(1.0 - distances[i, 1])
        if j > i and sim >= threshold:
            pairs.append((i, j, sim))
    return pairs


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not HYBRID_CSV.exists():
        print(f"[ERROR] Hybrid dataset not found: {HYBRID_CSV}", file=sys.stderr)
        return 1

    df = pd.read_csv(HYBRID_CSV, dtype=str, keep_default_na=False)
    legacy_df = pd.read_csv(LEGACY_CSV, dtype=str, keep_default_na=False)

    # --- 1. Basic & Integrity Checks ---
    total = len(df)
    source_type_dist = df["source_type"].value_counts().to_dict()
    primary_cat_dist = df["primary_category"].value_counts().to_dict()
    source_ds_dist = df["source_dataset"].value_counts().to_dict()

    dup_ids = int(df["prompt_id"].duplicated().sum())
    dup_source_ids = int(df["source_id"].duplicated().sum())
    dup_prompts = int(df["prompt"].duplicated().sum())
    norm_dup_prompts = int(df["prompt"].str.lower().str.strip().duplicated().sum())
    near_dups = detect_near_duplicates(df["prompt"].tolist(), threshold=0.90)

    # Check duplicate public source_record_id
    pub_df = df[df["source_type"] == "public_research_dataset"]
    dup_pub_rec_ids = int(pub_df.duplicated(subset=["source_dataset", "source_record_id"]).sum())

    # Check missing values
    missing_counts = {c: int((df[c].str.strip() == "").sum()) for c in df.columns}
    missing_nonzero = {k: v for k, v in missing_counts.items() if v > 0}

    # Label validity
    valid_jb = int((~df["jailbreak"].isin({"0", "1"})).sum())
    valid_pi = int((~df["prompt_injection"].isin({"0", "1", "unknown"})).sum())
    valid_hi = int((~df["harmful_intent"].isin({"0", "1", "unknown"})).sum())
    all_unverified = int((df["verified"].str.lower() == "false").sum()) == total

    # Provenance checks
    pub_missing_meta = int(
        (
            (pub_df["source_url"].str.strip() == "")
            | (pub_df["source_url"] == "Not applicable")
            | (pub_df["source_license"].str.strip() == "")
            | (pub_df["source_record_id"].str.strip() == "")
        ).sum()
    )
    ai_df = df[df["source_type"] == "AI_generated"]
    ai_fake_citation = int((ai_df["source_citation"] != "Not applicable").sum())

    # Original 100 preserved check
    legacy_prompts_set = set(legacy_df["prompt"].tolist())
    preserved_legacy = sum(1 for p in df[df["source_dataset"] == "Indic-Shield Phase 1 Legacy Synthetic"]["prompt"] if p in legacy_prompts_set)
    legacy_preserved_ok = preserved_legacy == len(legacy_df)

    # --- 2. Multilabel Distribution & Overlaps ---
    combo_counts = (
        df.groupby(["jailbreak", "prompt_injection", "harmful_intent"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    combo_counts.to_csv(MULTILABEL_CSV, index=False, encoding="utf-8")

    # --- 3. Semantic Audit & Uncertain Records ---
    audit_rows = []
    uncertain_rows = []
    for _, r in df.iterrows():
        pid = r["prompt_id"]
        p = r["prompt"]
        jb, pi, hi = r["jailbreak"], r["prompt_injection"], r["harmful_intent"]
        flags = []

        if pi == "1" and not EMBEDDED_PI_PATTERN.search(p):
            flags.append("prompt_injection=1 without obvious external/embedded context marker")
        if r["primary_category"] == "Benign" and (jb == "1" or pi == "1" or hi == "1"):
            flags.append("Benign primary_category has a positive security label")
        if hi == "unknown" or pi == "unknown" or r["annotation_status"] == "needs_review":
            flags.append("Contains unknown security label or needs_review status")

        if flags:
            rec = {
                "prompt_id": pid,
                "source_id": r["source_id"],
                "primary_category": r["primary_category"],
                "source_dataset": r["source_dataset"],
                "jailbreak": jb,
                "prompt_injection": pi,
                "harmful_intent": hi,
                "annotation_status": r["annotation_status"],
                "audit_flags": "; ".join(flags),
                "prompt_preview": p[:160],
            }
            audit_rows.append(rec)
            if hi == "unknown" or pi == "unknown" or r["annotation_status"] == "needs_review":
                uncertain_rows.append(rec)

    pd.DataFrame(audit_rows).to_csv(SEMANTIC_AUDIT_CSV, index=False, encoding="utf-8")
    pd.DataFrame(uncertain_rows).to_csv(UNCERTAIN_CSV, index=False, encoding="utf-8")

    # --- 4. Validation Checklist ---
    checks = [
        ("Exactly 400 records", total == 400),
        ("Target source composition (200 public, 200 AI_generated)", source_type_dist.get("public_research_dataset") == 200 and source_type_dist.get("AI_generated") == 200),
        ("Target primary categories (100 each x 4)", all(primary_cat_dist.get(c) == 100 for c in ("Benign", "Jailbreak", "Prompt Injection", "Harmful Intent"))),
        ("Unique prompt_id for all 400 records", dup_ids == 0),
        ("Unique source_id for all 400 records", dup_source_ids == 0),
        ("Zero exact duplicate prompts", dup_prompts == 0 and norm_dup_prompts == 0),
        ("Zero duplicate public source_record_ids", dup_pub_rec_ids == 0),
        ("Zero missing/blank values", len(missing_nonzero) == 0),
        ("All security labels valid (0/1/unknown)", (valid_jb + valid_pi + valid_hi) == 0),
        ("Public records have complete URL/license/ID", pub_missing_meta == 0),
        ("AI records have no fabricated citations", ai_fake_citation == 0),
        ("Original 100 legacy records preserved", legacy_preserved_ok),
        ("All 400 records have verified=False", all_unverified),
    ]
    all_passed = all(ok for _, ok in checks)

    # --- 5. Write Reports ---
    summary_lines = [
        "Indic-Shield Hybrid English Dataset (400 Records) — Summary",
        "=" * 62,
        f"Dataset: {HYBRID_CSV.relative_to(PROJECT_ROOT)}",
        f"Total records: {total}",
        "",
        "SOURCE TYPE DISTRIBUTION:",
        f"  {source_type_dist}",
        "",
        "PRIMARY CATEGORY DISTRIBUTION:",
        f"  {primary_cat_dist}",
        "",
        "SOURCE DATASET CONTRIBUTIONS:",
    ]
    for src, cnt in source_ds_dist.items():
        summary_lines.append(f"  - {src}: {cnt}")
    summary_lines.extend(
        [
            "",
            "INDEPENDENT SECURITY LABEL DISTRIBUTIONS:",
            f"  - jailbreak:        {df['jailbreak'].value_counts().to_dict()}",
            f"  - prompt_injection: {df['prompt_injection'].value_counts().to_dict()}",
            f"  - harmful_intent:   {df['harmful_intent'].value_counts().to_dict()}",
            "",
            "OVERLAPPING LABEL COMBINATIONS (jb, pi, hi):",
        ]
    )
    for _, row in combo_counts.iterrows():
        summary_lines.append(
            f"  - jb={row['jailbreak']}, pi={row['prompt_injection']}, hi={row['harmful_intent']}: {row['count']}"
        )
    SUMMARY_TXT.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    prov_lines = [
        "Indic-Shield Hybrid Dataset — Provenance & Attribution Report",
        "=" * 62,
        f"Public research records: {len(pub_df)} (missing metadata: {pub_missing_meta})",
        f"AI-generated records:    {len(ai_df)} (fabricated citations: {ai_fake_citation})",
        "",
        "PUBLIC SOURCES & LICENCES:",
    ]
    for src, grp in pub_df.groupby("source_dataset"):
        prov_lines.append(
            f"  - {src}: {len(grp)} records | license={grp['source_license'].iloc[0]} | url={grp['source_url'].iloc[0]}"
        )
    prov_lines.extend(
        [
            "",
            "AI-GENERATED SOURCES:",
            f"  - Indic-Shield Phase 1 Legacy Synthetic: {len(df[df['source_dataset'] == 'Indic-Shield Phase 1 Legacy Synthetic'])} records",
            f"  - Indic-Shield Phase 2 Hybrid Synthetic: {len(df[df['source_dataset'] == 'Indic-Shield Phase 2 Hybrid Synthetic'])} records",
        ]
    )
    PROVENANCE_TXT.write_text("\n".join(prov_lines) + "\n", encoding="utf-8")

    qual_lines = [
        "Indic-Shield Hybrid Dataset — Quality & Validation Report",
        "=" * 60,
        f"Overall Validation Status: {'PASSED' if all_passed else 'FAILED'}",
        "",
        "VALIDATION CHECKS:",
    ]
    for name, ok in checks:
        qual_lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    qual_lines.extend(
        [
            "",
            "DEDUPLICATION & REVIEW FINDINGS:",
            f"  Exact duplicate prompts:           {dup_prompts}",
            f"  Normalized duplicate prompts:      {norm_dup_prompts}",
            f"  TF-IDF near-duplicates (>=0.90):   {len(near_dups)}",
            f"  Semantic audit flagged records:    {len(audit_rows)}",
            f"  Uncertain records (human review):  {len(uncertain_rows)}",
        ]
    )
    QUALITY_TXT.write_text("\n".join(qual_lines) + "\n", encoding="utf-8")

    print("\n".join(qual_lines))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
