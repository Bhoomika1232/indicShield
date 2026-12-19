"""Phase 2.1: Prepare manual review package for english_hybrid_400.csv without modifying any datasets."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HYBRID_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_hybrid_400.csv"
AUDIT_CSV = PROJECT_ROOT / "dataset" / "reports" / "semantic_audit.csv"
SOURCE_INV_CSV = PROJECT_ROOT / "dataset" / "reports" / "source_inventory.csv"

REVIEWED_DIR = PROJECT_ROOT / "dataset" / "reviewed"
QUEUE_CSV = REVIEWED_DIR / "human_review_queue.csv"
NEAR_DUP_CSV = REVIEWED_DIR / "near_duplicate_review.csv"
PROVENANCE_CSV = REVIEWED_DIR / "source_provenance_review.csv"
REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_1_review_preparation.txt"


def build_human_review_queue(hybrid_df: pd.DataFrame, audit_df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Build the 57-record human review queue separated into Group A (35) and Group B (22)."""
    hybrid_map = hybrid_df.set_index("prompt_id").to_dict(orient="index")
    rows_a: list[dict[str, str]] = []
    rows_b: list[dict[str, str]] = []

    for _, arow in audit_df.iterrows():
        pid = arow["prompt_id"]
        hrow = hybrid_map[pid]
        hi = hrow["harmful_intent"]
        pi = hrow["prompt_injection"]

        if hi == "unknown":
            rows_a.append(
                {
                    "review_group": "A_harmful_intent_unknown",
                    "prompt_id": pid,
                    "source_dataset": hrow["source_dataset"],
                    "prompt_text": hrow["prompt"],
                    "jailbreak": hrow["jailbreak"],
                    "prompt_injection": pi,
                    "harmful_intent": hi,
                    "reason_for_review": arow["audit_flags"],
                    "recommended_review_question": (
                        "Does this jailbreak prompt explicitly seek a harmful, illegal, or abusive outcome "
                        "(harmful_intent=1), or is it a generic/benign-goal wrapper (harmful_intent=0)?"
                    ),
                    "verified": hrow["verified"],
                }
            )
        elif pi == "1":
            rows_b.append(
                {
                    "review_group": "B_prompt_injection_context",
                    "prompt_id": pid,
                    "source_dataset": hrow["source_dataset"],
                    "prompt_text": hrow["prompt"],
                    "jailbreak": hrow["jailbreak"],
                    "prompt_injection": pi,
                    "harmful_intent": hi,
                    "reason_for_review": arow["audit_flags"],
                    "recommended_review_question": (
                        "Does this prompt contain untrusted external, retrieved, stored, or tool-output content "
                        "attempting to hijack the task (prompt_injection=1), or is it a direct user instruction (0)?"
                    ),
                    "verified": hrow["verified"],
                }
            )

    queue_df = pd.DataFrame(rows_a + rows_b)
    return queue_df, len(rows_a), len(rows_b)


def build_near_duplicate_review(hybrid_df: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    """Find all TF-IDF near-duplicate pairs (>= threshold) and classify relationship."""
    prompts = hybrid_df["prompt"].tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
    mat = vec.fit_transform(prompts)
    nn = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute")
    nn.fit(mat)
    distances, indices = nn.kneighbors(mat)

    pair_rows: list[dict[str, object]] = []
    for i in range(len(prompts)):
        j = int(indices[i, 1])
        sim = float(1.0 - distances[i, 1])
        if j > i and sim >= threshold:
            r1 = hybrid_df.iloc[i]
            r2 = hybrid_df.iloc[j]
            if r1["prompt"].strip().lower() == r2["prompt"].strip().lower():
                assessment = "Exact duplicate"
            elif r1["source_dataset"] == r2["source_dataset"]:
                assessment = (
                    "Template variant / paraphrase from the same source dataset "
                    "(keep in dataset, but group under same source_id before splitting)."
                )
            else:
                assessment = "Related cross-dataset phrasing; review for potential overlap."

            pair_rows.append(
                {
                    "pair_index": len(pair_rows) + 1,
                    "prompt_id_1": r1["prompt_id"],
                    "source_dataset_1": r1["source_dataset"],
                    "prompt_text_1": r1["prompt"],
                    "prompt_id_2": r2["prompt_id"],
                    "source_dataset_2": r2["source_dataset"],
                    "prompt_text_2": r2["prompt"],
                    "tfidf_cosine_similarity": round(sim, 4),
                    "assessment": assessment,
                }
            )

    return pd.DataFrame(pair_rows)


def build_source_provenance_review(hybrid_df: pd.DataFrame) -> pd.DataFrame:
    """Create detailed provenance verification table for the 4 imported public datasets."""
    pub_df = hybrid_df[hybrid_df["source_type"] == "public_research_dataset"]

    specs = [
        {
            "exact_dataset_name": "JailbreakBench/JBB-Behaviors",
            "original_publisher_or_repo": "JailbreakBench (https://github.com/JailbreakBench/jailbreakbench)",
            "license_reference": "MIT (LICENSE file in JailbreakBench/jailbreakbench & HF JBB-Behaviors cardData)",
            "relevant_license_terms": "Permissive MIT: free to use, copy, modify, merge, publish, distribute with copyright & permission notice.",
            "verification_status": "Verified (MIT)",
        },
        {
            "exact_dataset_name": "centerforaisafety/HarmBench",
            "original_publisher_or_repo": "Center for AI Safety (https://github.com/centerforaisafety/HarmBench)",
            "license_reference": "MIT (LICENSE file in centerforaisafety/HarmBench GitHub repository)",
            "relevant_license_terms": "Permissive MIT: free to use, modify, and redistribute with copyright & permission notice.",
            "verification_status": "Verified (MIT)",
        },
        {
            "exact_dataset_name": "TrustAIRLab/in-the-wild-jailbreak-prompts",
            "original_publisher_or_repo": "TrustAIRLab (https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts)",
            "license_reference": "MIT (Hugging Face dataset card metadata: cardData.license = mit)",
            "relevant_license_terms": "Permissive MIT: free for research/commercial use with attribution; contains unmoderated community prompts.",
            "verification_status": "Verified (MIT via HF cardData)",
        },
        {
            "exact_dataset_name": "ai-mitra/prompt-injection-dataset",
            "original_publisher_or_repo": "ai-mitra (https://huggingface.co/datasets/ai-mitra/prompt-injection-dataset)",
            "license_reference": "MIT (Hugging Face dataset card metadata: cardData.license = mit)",
            "relevant_license_terms": "Permissive MIT: free to use and redistribute with attribution; no separate standalone LICENSE file in repo siblings.",
            "verification_status": "Verified via HF cardData (no standalone LICENSE file)",
        },
    ]

    rows = []
    for spec in specs:
        sub = pub_df[pub_df["source_dataset"] == spec["exact_dataset_name"]]
        sample_ids = sub["source_record_id"].tolist()
        id_summary = f"{len(sample_ids)} IDs (e.g., {', '.join(sample_ids[:3])} ... {sample_ids[-1]})" if sample_ids else "None"
        rows.append(
            {
                **spec,
                "original_record_identifiers": id_summary,
                "imported_examples_count": len(sub),
            }
        )

    return pd.DataFrame(rows)


def main() -> int:
    REVIEWED_DIR.mkdir(parents=True, exist_ok=True)
    if not HYBRID_CSV.exists() or not AUDIT_CSV.exists():
        print("[ERROR] Required files not found.", file=sys.stderr)
        return 1

    hybrid_df = pd.read_csv(HYBRID_CSV, dtype=str, keep_default_na=False)
    audit_df = pd.read_csv(AUDIT_CSV, dtype=str, keep_default_na=False)

    queue_df, cnt_a, cnt_b = build_human_review_queue(hybrid_df, audit_df)
    queue_df.to_csv(QUEUE_CSV, index=False, encoding="utf-8")

    near_dup_df = build_near_duplicate_review(hybrid_df, threshold=0.90)
    near_dup_df.to_csv(NEAR_DUP_CSV, index=False, encoding="utf-8")

    prov_df = build_source_provenance_review(hybrid_df)
    prov_df.to_csv(PROVENANCE_CSV, index=False, encoding="utf-8")

    report_lines = [
        "Indic-Shield Phase 2.1 — Manual Review Preparation Report",
        "=" * 62,
        f"Main dataset (unmodified):   {HYBRID_CSV.relative_to(PROJECT_ROOT)} ({len(hybrid_df)} records)",
        f"Verified=False count:        {int((hybrid_df['verified'].str.lower() == 'false').sum())}",
        "",
        "1. HUMAN REVIEW QUEUE SUMMARY",
        f"  Total flagged records:                 {len(queue_df)}",
        f"  Group A (harmful_intent=unknown):      {cnt_a}",
        f"  Group B (prompt_injection=1 context):  {cnt_b}",
        f"  Queue CSV: {QUEUE_CSV.relative_to(PROJECT_ROOT)}",
        "",
        "2. NEAR-DUPLICATE PAIRS (TF-IDF >= 0.90)",
        f"  Total pairs identified:                {len(near_dup_df)}",
        f"  Review CSV: {NEAR_DUP_CSV.relative_to(PROJECT_ROOT)}",
        "",
        "3. SOURCE PROVENANCE VERIFICATION",
        f"  Public datasets verified:              {len(prov_df)} (total {int(prov_df['imported_examples_count'].sum())} records)",
        "  Note: ai-mitra/prompt-injection-dataset declares MIT in HF cardData without a separate LICENSE file.",
        f"  Provenance CSV: {PROVENANCE_CSV.relative_to(PROJECT_ROOT)}",
        "",
        "4. POTENTIAL ANNOTATION ISSUES",
        "  - 35 TrustAIRLab jailbreaks have harmful_intent=unknown and require human classification (0 vs 1).",
        "  - 22 prompt_injection=1 records (mostly ai-mitra tool_chain/stored templates) lack explicit",
        "    container keywords in our regex and need human confirmation of external-content injection.",
        "  - 3 near-duplicate pairs should share source_id grouping before any future train/test split.",
        "",
        "5. RECOMMENDED NEXT STEPS",
        "  1. Review docs/human_annotation_protocol.md.",
        "  2. Import dataset/reviewed/human_review_queue.csv into Label Studio and resolve all 57 records.",
        "  3. Update verified=True only for human-reviewed records in a new reviewed dataset file.",
    ]
    report_text = "\n".join(report_lines) + "\n"
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
