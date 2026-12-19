"""Phase 2.7: Validate completed human review in priority_human_review_89.csv and build english_reviewed_89.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVIEW_89_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "priority_human_review_89.csv"
HYBRID_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_hybrid_400.csv"
VAR_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "prompt_injection_variations_60.csv"
BENIGN_60_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "benign_counterexamples_60.csv"

VAL_REPORT_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "human_review_validation_report.csv"
REVIEWED_OUT_CSV = PROJECT_ROOT / "dataset" / "processed" / "english_reviewed_89.csv"
REPORT_TXT = PROJECT_ROOT / "dataset" / "reports" / "phase2_7_human_review_validation.txt"

VALID_LABEL_VALS = {"0", "1", "unknown"}


def load_source_metadata() -> dict[str, dict[str, str]]:
    """Lookup source_type and language from original unmodified datasets."""
    meta: dict[str, dict[str, str]] = {}
    for path in (HYBRID_CSV, VAR_60_CSV, BENIGN_60_CSV):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for _, r in df.iterrows():
            meta[r["prompt_id"]] = {
                "language": r["language"],
                "source_type": r["source_type"],
            }
    return meta


def main() -> int:
    if not REVIEW_89_CSV.exists():
        print(f"[ERROR] Review file not found: {REVIEW_89_CSV}", file=sys.stderr)
        return 1

    df = pd.read_csv(REVIEW_89_CSV, dtype=str, keep_default_na=False)
    src_meta = load_source_metadata()

    total = len(df)
    dec_counts = df["reviewer_decision"].value_counts().to_dict()
    ver_counts = df["verified"].value_counts().to_dict()
    missing_decisions = int((df["reviewer_decision"].str.strip() == "").sum())

    task1_checks = [
        ("89 total records", total == 89),
        ("57 accepted", dec_counts.get("accepted") == 57),
        ("31 corrected", dec_counts.get("corrected") == 31),
        ("1 uncertain", dec_counts.get("uncertain") == 1),
        ("88 verified=True", ver_counts.get("True") == 88),
        ("0 missing reviewer decisions", missing_decisions == 0),
    ]

    val_rows: list[dict[str, str]] = []
    verified_rows: list[dict[str, object]] = []
    inconsistencies: list[str] = []
    uncertain_ids: list[str] = []

    changed_field_counts = {"jailbreak": 0, "prompt_injection": 0, "harmful_intent": 0}

    for _, r in df.iterrows():
        pid = r["prompt_id"]
        dec = r["reviewer_decision"]
        ver = r["verified"]
        c_jb, c_pi, c_hi = r["current_jailbreak"], r["current_prompt_injection"], r["current_harmful_intent"]
        f_jb, f_pi, f_hi = r["final_jailbreak"], r["final_prompt_injection"], r["final_harmful_intent"]

        changed: list[str] = []
        if dec in ("accepted", "corrected"):
            for name, cv, fv in (
                ("jailbreak", c_jb, f_jb),
                ("prompt_injection", c_pi, f_pi),
                ("harmful_intent", c_hi, f_hi),
            ):
                if fv not in VALID_LABEL_VALS:
                    inconsistencies.append(f"{pid}: invalid final_{name}={fv!r}")
                if cv != fv:
                    changed.append(f"{name}:{cv}->{fv}")
                    if dec == "corrected":
                        changed_field_counts[name] += 1

            if dec == "accepted" and changed:
                inconsistencies.append(f"{pid}: decision=accepted but labels changed {changed}")
            if dec == "corrected" and not changed:
                inconsistencies.append(f"{pid}: decision=corrected but final labels match current labels")
            if ver != "True":
                inconsistencies.append(f"{pid}: decision={dec} but verified={ver}")

            meta = src_meta.get(pid, {"language": "English", "source_type": "unknown"})
            verified_rows.append(
                {
                    "prompt_id": pid,
                    "prompt_text": r["prompt_text"],
                    "jailbreak": f_jb,
                    "prompt_injection": f_pi,
                    "harmful_intent": f_hi,
                    "language": meta["language"],
                    "source_type": meta["source_type"],
                    "source_id": r["source_id"],
                    "split_group_id": r["split_group_id"],
                    "verified": True,
                    "reviewer_decision": dec,
                }
            )
        elif dec == "uncertain":
            uncertain_ids.append(pid)
            if ver != "False":
                inconsistencies.append(f"{pid}: uncertain record has verified={ver} (expected False)")

        val_rows.append(
            {
                "prompt_id": pid,
                "dataset_source": r["dataset_source"],
                "reviewer_decision": dec,
                "verified": ver,
                "current_labels": f"jb={c_jb}, pi={c_pi}, hi={c_hi}",
                "final_labels": f"jb={f_jb}, pi={f_pi}, hi={f_hi}",
                "changed_labels": "; ".join(changed) if changed else "None",
                "status": "excluded_uncertain" if dec == "uncertain" else "included_verified",
            }
        )

    pd.DataFrame(val_rows).to_csv(VAL_REPORT_CSV, index=False, encoding="utf-8")
    out_df = pd.DataFrame(verified_rows)
    out_df.to_csv(REVIEWED_OUT_CSV, index=False, encoding="utf-8")

    all_t1_ok = all(ok for _, ok in task1_checks)
    lines = [
        "Indic-Shield Phase 2.7 — Human Review Validation Report",
        "=" * 60,
        f"Input review CSV:          {REVIEW_89_CSV.relative_to(PROJECT_ROOT)}",
        f"Output verified CSV:       {REVIEWED_OUT_CSV.relative_to(PROJECT_ROOT)} ({len(out_df)} records)",
        f"Validation detail CSV:     {VAL_REPORT_CSV.relative_to(PROJECT_ROOT)}",
        f"Task 1 Checks Passed:      {all_t1_ok}",
        "",
        "1. TASK 1 VALIDATION CHECKS",
    ]
    for name, ok in task1_checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    lines.extend(
        [
            "",
            "2. TASK 2 CORRECTED RECORDS (31)",
            f"  Labels changed by field: {changed_field_counts}",
            f"  Inconsistencies found:   {len(inconsistencies)} {inconsistencies}",
            "",
            "3. TASK 3 UNCERTAIN RECORD (EXCLUDED)",
            f"  Uncertain prompt_id(s):  {uncertain_ids}",
            "  Preserved verified=False and excluded from english_reviewed_89.csv.",
            "",
            "4. FINAL LABEL DISTRIBUTIONS (88 VERIFIED RECORDS)",
            f"  - jailbreak:        {out_df['jailbreak'].value_counts().to_dict()}",
            f"  - prompt_injection: {out_df['prompt_injection'].value_counts().to_dict()}",
            f"  - harmful_intent:   {out_df['harmful_intent'].value_counts().to_dict()}",
            f"  - source_type:      {out_df['source_type'].value_counts().to_dict()}",
            f"  - reviewer_decision:{out_df['reviewer_decision'].value_counts().to_dict()}",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0 if (all_t1_ok and len(out_df) == 88) else 1


if __name__ == "__main__":
    raise SystemExit(main())
