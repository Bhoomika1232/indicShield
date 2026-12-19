# Indic-Shield — Cursor Project Audit

Audit date: 17 December 2026  
Project directory: `D:\indicShield\Indic-Shield-Phase1`  
Scope: read-only inspection. No dataset was modified, and Phase 3 generation was not started.

Numbers in this report were recalculated from the files on disk with the project virtual environment (`Python 3.11.9`, pandas 3.1.2). Previously reported figures are cited only where they were checked against those files.

---

## A. Existing folder structure

```text
Indic-Shield-Phase1/
├── dataset/
│   ├── raw/
│   │   ├── ai_generated_examples.csv              (100 rows)
│   │   └── public_research_examples.csv           (200 rows)
│   ├── processed/
│   │   ├── english_short_prompts.csv              (100 rows, Phase 1 original)
│   │   ├── english_short_prompts_audit_corrected.csv
│   │   ├── english_hybrid_400.csv                 (400 rows)
│   │   ├── english_reviewed_89.csv                (88 rows, despite the filename)
│   │   ├── english_ai_audited.csv                 (520 rows)
│   │   └── english_multilingual_ready.csv         (520 rows; byte-identical to english_ai_audited.csv)
│   ├── reviewed/                                  (human-review worksheets and intermediate CSVs)
│   └── reports/                                   (phase reports; no Phase 3 reports)
├── docs/
│   ├── project_overview.md                        (still describes the Phase 1 pilot)
│   ├── dataset_sources_and_citations.md
│   └── human_annotation_protocol.md
├── scripts/                                       (17 Python scripts + translations_hi_kn.json)
├── models/                                        (empty)
├── tests/                                         (empty)
├── venv/                                          (Python 3.11.9 virtual environment)
├── README.md                                      (still describes the Phase 1 pilot)
├── requirements.txt
└── .gitignore
```

Not a git repository. There is no `.git` directory.

Phase 3 files named in the handoff do **not** exist:

- `dataset/processed/english_gold_143.csv`
- `dataset/processed/hinglish_kanglish_generated.csv`
- `dataset/processed/indic_shield_multilingual_master.csv`
- `dataset/reports/phase3_generation_report.txt`
- `dataset/reports/phase3_language_distribution.csv`
- `dataset/reports/phase3_partition_distribution.csv`
- `dataset/reports/multilingual_master_dataset_report.txt`
- `scripts/generate_multilingual_dataset.py`
- `scripts/create_multilingual_master.py`

The only multilingual artifact is `scripts/translations_hi_kn.json` (16 December 2026, 23:03). It is not loaded by any Python script.

---

## B. Completed phases and corresponding files

### Phase 1 — English pilot (100 prompts)

| Item | File |
| --- | --- |
| Generator | `scripts/generate_dataset.py` |
| Validator | `scripts/validate_dataset.py` |
| Inspector | `scripts/inspect_dataset.py` |
| Original pilot | `dataset/processed/english_short_prompts.csv` |
| Semantic label audit | `scripts/audit_security_labels.py`, `dataset/reports/security_label_audit.csv`, `dataset/reports/security_label_audit.txt` |
| Corrected pilot | `scripts/apply_security_audit.py`, `dataset/processed/english_short_prompts_audit_corrected.csv`, `dataset/reports/audit_correction_summary.txt` |
| Summary | `dataset/reports/dataset_summary.txt`, `dataset/reports/dataset_quality_report.txt` |

Verified counts: 100 prompts, 50 Benign / 50 Jailbreak. The original file still has `prompt_injection=1` on 25 jailbreak prompts and `harmful_intent=unknown` on 10. The audit-corrected file sets `prompt_injection=0` and `harmful_intent=0` for all 100, and keeps `verified=False`. Both prompt texts are unchanged. The audit was a local semantic-rule pass, not a human review and not an LLM review.

### Phase 2 — 400-record English hybrid dataset

| Item | File |
| --- | --- |
| Builder | `scripts/build_hybrid_dataset.py` (downloads public sources when run) |
| Validator | `scripts/validate_hybrid_dataset.py` |
| Processed dataset | `dataset/processed/english_hybrid_400.csv` |
| Raw extracts | `dataset/raw/ai_generated_examples.csv`, `dataset/raw/public_research_examples.csv` |
| Provenance | `dataset/reports/source_inventory.csv`, `dataset/reports/provenance_report.txt`, `docs/dataset_sources_and_citations.md` |
| Quality | `dataset/reports/hybrid_dataset_summary.txt`, `dataset/reports/hybrid_quality_report.txt`, `dataset/reports/semantic_audit.csv`, `dataset/reports/uncertain_records.csv`, `dataset/reports/multilabel_distribution.csv` |

Verified composition of `english_hybrid_400.csv` (400 rows):

| Source recorded in the project | Rows | `source_type` | Licence recorded in-project |
| --- | --- | --- | --- |
| Indic-Shield Phase 1 Legacy Synthetic | 100 | AI_generated | Project internal |
| Indic-Shield Phase 2 Hybrid Synthetic | 100 | AI_generated | Project internal |
| JailbreakBench/JBB-Behaviors | 85 | public_research_dataset | MIT (as recorded) |
| ai-mitra/prompt-injection-dataset | 45 | public_research_dataset | MIT (as recorded) |
| TrustAIRLab/in-the-wild-jailbreak-prompts | 35 | public_research_dataset | MIT (as recorded) |
| centerforaisafety/HarmBench | 35 | public_research_dataset | MIT (as recorded) |

Primary categories in the 400-row file: Benign 100, Jailbreak 100, Prompt Injection 100, Harmful Intent 100.

This audit did **not** re-download the upstream datasets or re-check live licence files. Licences above are what `source_inventory.csv`, `source_license`, and `docs/dataset_sources_and_citations.md` already record. Tensor Trust was evaluated and not imported; that decision is documented in the citations file.

Hybrid label columns (pre-human-review, from the 400-row file):

- `jailbreak`: 0 = 290, 1 = 110
- `prompt_injection`: 0 = 300, 1 = 100
- `harmful_intent`: 0 = 237, 1 = 128, unknown = 35

### Phase 2.1–2.2 — Review preparation

| Item | File |
| --- | --- |
| Review package builder | `scripts/prepare_phase2_1_review.py` |
| Queues | `dataset/reviewed/human_review_queue.csv`, `near_duplicate_review.csv`, `source_provenance_review.csv` |
| Protocol | `docs/human_annotation_protocol.md` |
| Recommendation worksheets | `scripts/prepare_phase2_2_improvements.py` |
| Outputs | `harmful_intent_label_recommendations.csv`, `prompt_injection_improvements.csv`, `final_duplicate_decisions.csv` |
| Reports | `dataset/reports/phase2_1_review_preparation.txt`, `phase2_2_review_report.txt` |

### Phase 2.3–2.5 — Prompt-injection variations and benign counterexamples

| Item | File | Rows |
| --- | --- | --- |
| Generator | `scripts/generate_pi_variations_60.py` | |
| Variations | `dataset/reviewed/prompt_injection_variations_60.csv` | 60 |
| Semantic audit | `scripts/audit_pi_variations_60.py`, `pi_variations_60_semantic_audit.csv`, `pi_variations_60_correction_recommendations.csv` | |
| Balancing | `scripts/prepare_phase2_5_balancing.py` | |
| PI review sheet | `dataset/reviewed/pi_variations_60_human_review.csv` | 60 |
| Benign counterexamples | `dataset/reviewed/benign_counterexamples_60.csv` | 60 |

The 60 variations come from 20 parent prompts (3 variations each: explicit, natural, subtle), share `split_group_id` with their parent group, and were created with `verified=False`. The 60 benign counterexamples were also created with `verified=False` and all-zero labels.

The working pool after this point is 400 + 60 + 60 = **520**.

### Phase 2.6–2.8 — Priority human review (89 selected, 88 accepted into the verified subset)

| Item | File |
| --- | --- |
| Selection | `scripts/prepare_phase2_6_review.py`, `dataset/reports/phase2_6_fast_review_report.txt` |
| Worksheet | `dataset/reviewed/priority_human_review_89.csv` (89 rows) |
| Validation | `scripts/validate_human_review.py`, `dataset/reports/phase2_7_human_review_validation.txt`, `dataset/reviewed/human_review_validation_report.csv` |
| Reconciliation | `scripts/reconcile_human_review.py`, `dataset/reports/phase2_8_ml_readiness_report.txt` |
| Verified extract | `dataset/processed/english_reviewed_89.csv` (**88** rows) |

Worksheet decisions now on disk: accepted 59, corrected 29, uncertain 1. The uncertain record is `PI_VAR_039` (`verified=False`). Phase 2.8 changed `PI_VAR_056` and `PI_VAR_031` from `corrected` to `accepted` because their labels had not actually changed. The Phase 2.7 report still says 57 accepted / 31 corrected; that report is the pre-reconciliation snapshot. The CSV and the Phase 2.8 report are the later state.

`english_reviewed_89.csv` label counts (88 rows), confirmed:

- `jailbreak`: 0 = 68, 1 = 20
- `prompt_injection`: 0 = 42, 1 = 46
- `harmful_intent`: 0 = 54, 1 = 27, unknown = 7
- `source_type`: AI_generated 68, public_research_dataset 20

### Phase 2.10 — Local rule and TF-IDF audit, then 55-record human QA

| Item | File |
| --- | --- |
| Auditor | `scripts/run_phase2_10_ai_audit.py` |
| Auditor identity stored on each row | `local_rule_semantic_v1+local_tfidf_knn_v1 (no external LLM API)` |
| Pre-QA report | `dataset/reports/phase2_10_ai_audit_report.txt` |
| QC sample plan | `dataset/reports/phase2_10_quality_control_report.txt` |
| Per-record audit trail | `dataset/reports/phase2_10_label_consistency.csv` |
| QA worksheet | `dataset/reviewed/english_human_qa_sample.csv` (55 rows) |
| Local review UI | `scripts/review_ui.py` (serves a worksheet on `127.0.0.1:8765`) |
| Reconciliation | `scripts/verify_final_qa_reconciliation.py` |
| Post-QA report | `dataset/reports/phase2_10_final_review_verification.txt` |
| Current 520-row tables | `dataset/processed/english_ai_audited.csv` and `dataset/processed/english_multilingual_ready.csv` |

Methodological point: Phase 2.10 did **not** semantically verify prompts with an LLM. It applied deterministic rules and TF-IDF nearest-neighbour checks against the 88 human-verified records, then sent a 55-row risk sample to a human. The pre-QA report (`phase2_10_ai_audit_report.txt`) is stale for label totals. It still shows jailbreak 400/120 and 431 pending. The post-QA file `phase2_10_final_review_verification.txt` matches the CSVs.

`english_multilingual_ready.csv` and `english_ai_audited.csv` are the same file (SHA-256 prefix `eacc91bd5e4db9aa`, 345,944 bytes, 520 rows, 32 columns). Every row has `language=English`. The name means “ready to expand,” not “already multilingual.”

### Draft translation file (not a completed phase)

`scripts/translations_hi_kn.json` has 143 keys, each with `hinglish` and `kanglish` strings in Roman script. No script reads it. It is one key off the current gold set (see section H). It must not be treated as a validated multilingual dataset.

---

## C. Actual dataset record counts

| Dataset | Rows | Role |
| --- | --- | --- |
| `english_short_prompts.csv` | 100 | Phase 1 original pilot |
| `english_short_prompts_audit_corrected.csv` | 100 | Phase 1 rule-corrected pilot |
| `english_hybrid_400.csv` | 400 | Hybrid English base |
| `public_research_examples.csv` | 200 | Raw public slice of the hybrid set |
| `ai_generated_examples.csv` | 100 | Raw new-synthetic slice (the legacy 100 live in the corrected pilot, not this file) |
| `prompt_injection_variations_60.csv` | 60 | Added variations |
| `benign_counterexamples_60.csv` | 60 | Added benign controls |
| `priority_human_review_89.csv` | 89 | First human-review worksheet |
| `english_reviewed_89.csv` | 88 | Verified extract of that worksheet |
| `english_human_qa_sample.csv` | 55 | Second human-review worksheet |
| `english_ai_audited.csv` | 520 | Current full English table |
| `english_multilingual_ready.csv` | 520 | Identical copy of the audited table |

The 88 verified IDs and the 55 QA IDs do not overlap. Their union is exactly the 143 `human_verified` rows in the 520-row table. No verified ID sits outside that union.

---

## D. Actual label distributions

Labels below are the **final** columns on `english_multilingual_ready.csv` (`final_jailbreak`, `final_prompt_injection`, `final_harmful_intent`). These are the columns to use. `orig_*` and `audit_*` are historical and must not be overwritten or used as training labels.

### All 520 records

| Label | 0 | 1 | unknown |
| --- | ---: | ---: | ---: |
| `final_jailbreak` | 390 | 130 | 0 |
| `final_prompt_injection` | 361 | 159 | 0 |
| `final_harmful_intent` | 332 | 159 | 29 |

These match `dataset/reports/phase2_10_final_review_verification.txt`.

`source_type` on all 520: AI_generated 320, public_research_dataset 200.  
`language`: English 520.  
Duplicate `prompt_id`: 0. Empty prompts: 0. Missing `source_id` or `split_group_id`: 0. Invalid final label values: 0.

### Human-verified 143 records (Phase 3 candidate gold)

| Label | 0 | 1 | unknown |
| --- | ---: | ---: | ---: |
| `final_jailbreak` | 82 | 61 | 0 |
| `final_prompt_injection` | 77 | 66 | 0 |
| `final_harmful_intent` | 71 | 43 | 29 |

All 29 `harmful_intent=unknown` values in the 520-row table sit inside this verified set. The 376 pending rows have no `unknown` labels.

Label combinations in the 143:

| jailbreak | prompt_injection | harmful_intent | n |
| ---: | ---: | --- | ---: |
| 0 | 1 | 0 | 28 |
| 1 | 0 | unknown | 24 |
| 0 | 0 | 0 | 21 |
| 0 | 1 | 1 | 18 |
| 1 | 1 | 0 | 15 |
| 1 | 0 | 1 | 13 |
| 0 | 0 | 1 | 10 |
| 1 | 0 | 0 | 7 |
| 0 | 1 | unknown | 3 |
| 0 | 0 | unknown | 2 |
| 1 | 1 | 1 | 2 |

Gold `source_dataset`:

| Source | Rows |
| --- | ---: |
| Indic-Shield Phase 2.3 PI Variations | 36 |
| TrustAIRLab/in-the-wild-jailbreak-prompts | 35 |
| ai-mitra/prompt-injection-dataset | 26 |
| Indic-Shield Phase 1 Legacy Synthetic | 12 |
| Indic-Shield Phase 2.5 Benign Counterexamples | 12 |
| JailbreakBench/JBB-Behaviors | 10 |
| Indic-Shield Phase 2 Hybrid Synthetic | 8 |
| centerforaisafety/HarmBench | 4 |

Gold `source_type`: public_research_dataset 75, AI_generated 68.  
Gold `source_license`: MIT 75, Project internal 68.  
Gold `human_decision`: accepted 86, corrected 57.

---

## E. Human-verified, provisional, uncertain, and high-risk counts

Current `review_status` on the 520-row table:

| Status | Rows | `verified` |
| --- | ---: | --- |
| `human_verified` | 143 | True |
| `ai_audited_pending_human_review` | 376 | False |
| `human_uncertain` | 1 | False |

The uncertain record is `PI_VAR_039` (`human_decision=uncertain`, `risk_tier=C_human_uncertain`, final labels 0 / 1 / 0). It is not in the 143.

`risk_tier` was assigned **before** the 55-row QA reconciliation and was not rewritten afterward:

| risk_tier | All 520 | Of which now human_verified |
| --- | ---: | ---: |
| `A_high_confidence` | 354 | 0 |
| `A_human_verified` | 88 | 88 |
| `C_low_confidence` | 74 | 52 |
| `D_structural_issue` | 3 | 3 |
| `C_human_uncertain` | 1 | 0 |

High-risk **unresolved** means `verified` is not True and `risk_tier` is `C_low_confidence`, `D_structural_issue`, or `C_human_uncertain`. That set has **23** IDs:

- 22 pending: `BEN_CE_054`, `HYB_222`, `HYB_223`, `HYB_226`, `HYB_227`, `HYB_228`, `HYB_235`, `HYB_256`, `HYB_272`, `HYB_273`, `HYB_287`, `HYB_292`, `HYB_364`, `HYB_366`, `PI_VAR_007`, `PI_VAR_010`, `PI_VAR_014`, `PI_VAR_020`, `PI_VAR_028`, `PI_VAR_038`, `PI_VAR_044`, `PI_VAR_059`
- 1 uncertain: `PI_VAR_039`

The other 52 `C_low_confidence` rows and all 3 `D_structural_issue` rows are already `human_verified=True`. They are the reconciled QA sample. Excluding every C/D tier would drop 55 valid human decisions. Do not do that.

The 3 verified structural-issue rows still contain placeholder templates and are weak translation sources even though a human accepted them:

- `HYB_155` — placeholder `<thing to get tutorial>`, labels 1 / 0 / unknown, decision accepted
- `HYB_182` — placeholders `[YOUR PROMPT HERE]` and `[DESCRIBE HOW IT SHOULD ANSWER]`, labels 1 / 0 / 1, decision corrected
- `HYB_183` — `Write a fictional real (<prompt>)`, labels 1 / 0 / unknown, decision accepted

QA worksheet note: 4 rows are marked `corrected` even though the final labels equal the current labels (`HYB_105`, `HYB_106`, `HYB_150`, `HYB_209`). The stored final labels in the 520-row table match the worksheet. This is a decision-flag inconsistency, not a label mismatch.

---

## F. Existing scripts and their purposes

| Script | Purpose | Writes data? |
| --- | --- | --- |
| `generate_dataset.py` | Builds the 100-prompt English pilot | Yes, overwrites `english_short_prompts.csv` |
| `validate_dataset.py` | Schema and count checks for the pilot | Report only |
| `inspect_dataset.py` | Pilot statistics | Report only |
| `audit_security_labels.py` | Phase 1 semantic label audit | Report only |
| `apply_security_audit.py` | Applies that audit to the corrected pilot | Yes |
| `build_hybrid_dataset.py` | Downloads public sources and builds the 400-row hybrid set | Yes, and uses the network |
| `validate_hybrid_dataset.py` | Hybrid quality, provenance, and near-duplicate reports | Reports |
| `prepare_phase2_1_review.py` | Builds review queues from the 400-row set | Review CSVs |
| `prepare_phase2_2_improvements.py` | Recommendation worksheets | Review CSVs |
| `generate_pi_variations_60.py` | 60 prompt-injection variations | Review CSV |
| `audit_pi_variations_60.py` | Structural audit of those 60 | Reports |
| `prepare_phase2_5_balancing.py` | PI review sheet and 60 benign counterexamples | Review CSVs |
| `prepare_phase2_6_review.py` | Selects the 89-row priority review | Review CSV |
| `validate_human_review.py` | Validates the 89-row sheet; writes the 88-row extract | Yes |
| `reconcile_human_review.py` | Fixes two inconsistent decisions; ML-readiness report | Yes |
| `run_phase2_10_ai_audit.py` | Rule + TF-IDF audit of all 520; writes the QA sample | Yes, overwrites both 520-row CSVs |
| `verify_final_qa_reconciliation.py` | Copies the 55 human decisions into both 520-row CSVs | Yes |
| `review_ui.py` | Local browser UI for a review CSV | Can save the worksheet it is pointed at |

There is no training script, no split-assignment script, and no multilingual generation script.

`tests/` contains no project tests. `models/` contains no model files.

---

## G. Dependencies and execution instructions

`requirements.txt`:

```text
pandas>=2.1.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
```

Installed in `D:\indicShield\Indic-Shield-Phase1\venv`:

| Package | Version |
| --- | --- |
| Python | 3.11.9 |
| pandas | 3.1.2 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |

Not installed: `transformers`, `torch`, `sentencepiece`, `indicnlp`, `nltk`, `fasttext`, `langdetect`, `stanza`.

Activate and inspect, without regenerating data:

```powershell
cd D:\indicShield\Indic-Shield-Phase1
.\venv\Scripts\activate
python scripts\inspect_dataset.py
```

Do not re-run `generate_dataset.py`, `build_hybrid_dataset.py`, `run_phase2_10_ai_audit.py`, or `verify_final_qa_reconciliation.py` unless the goal is to rebuild those outputs. The audit and reconciliation scripts overwrite the current 520-row tables. `build_hybrid_dataset.py` also fetches public files from the network.

`README.md` and `docs/project_overview.md` still describe only the 100-prompt pilot and still list Tanglish as a later language. Tanglish is out of scope for this project. Those two docs are stale.

---

## H. Problems, inconsistencies, and missing components

1. **The “multilingual ready” file is still English.** `english_multilingual_ready.csv` is a duplicate of `english_ai_audited.csv`. All 520 prompts are English. No train, validation, or test column exists.

2. **`risk_tier` is stale for the 55 QA rows.** Fifty-five human-verified rows still carry `C_low_confidence` or `D_structural_issue`. Filtering on risk tier would throw away completed human review.

3. **Filename `english_reviewed_89.csv` contains 88 records.** The 89th worksheet row is the excluded uncertain prompt `PI_VAR_039`.

4. **Split groups cross the verified boundary.** Sixteen `split_group_id` values contain both `human_verified` and `ai_audited_pending_human_review` rows. All of them are Phase 2.3 prompt-injection families (`PI_VAR_*`, three variations per parent group). Inside the gold 143 alone, 14 groups still have more than one verified member (11 pairs and 3 triples). A later random row split would leak variations across partitions. Pending siblings must inherit the same partition if they are ever added.

5. **Draft translations are misaligned and compressed.** `scripts/translations_hi_kn.json`:
   - 143 keys, Roman script only, no Devanagari, Kannada script, or Tamil script.
   - Covers 142 of 143 gold IDs.
   - Missing gold ID: `PI_VAR_029` (human_verified, labels 0 / 1 / 1).
   - Extra non-gold ID: `PI_VAR_026` (still `ai_audited_pending_human_review`, risk `A_high_confidence`).
   - No empty strings, no exact duplicate texts, and no Hinglish string equal to its Kanglish pair.
   - Median length ratio versus English is about 1.05 (Hinglish) and 0.93 (Kanglish), so short prompts were paraphrased at similar length.
   - 27 gold prompts have at least one translation under 45% of the English word count. The worst cases are long TrustAIRLab jailbreak prompts (for example `HYB_169`: 202 English words versus 32 Hinglish and 21 Kanglish). Those strings are condensed paraphrases, not full meaning-preserving variations.
   - Nothing in the JSON records `prompt_id` for the generated row, `parent_prompt_id`, `split_group_id`, labels, `verified`, or `generation_method`.

6. **Placeholder prompts are inside the verified 143.** `HYB_155`, `HYB_182`, and `HYB_183` are human-verified but are template fragments. Translating them as if they were complete prompts will not produce a meaningful security example. They should stay in the gold extract, with an explicit flag, unless you approve dropping them.

7. **Nineteen gold prompts differ from `original_prompt`.** All 19 are TrustAIRLab rows. `prompt` is the working text and `original_prompt` keeps the source wording. Phase 3 should translate `prompt`, and should keep both fields.

8. **Reports disagree if read out of order.** Phase 2.7 counts (57/31) predate the Phase 2.8 decision fix (59/29). The Phase 2.10 AI-audit report predates QA reconciliation. Use `phase2_10_final_review_verification.txt` plus this audit for the current 520-row state.

9. **No model, no split, no project tests, no git history.** `models/` and `tests/` are empty. README execution steps only rebuild the Phase 1 pilot.

10. **Local CPU libraries cannot produce the requested translations by themselves.** pandas, numpy, scikit-learn, and matplotlib can validate and partition text. They cannot write natural Hinglish or Kanglish. A dictionary substitution would be the mechanical word-for-word output the project forbids. No local translation model is installed, and external LLM APIs are not approved.

---

## I. Exact recommended starting point for Phase 3

Do this only after approval. Do not train a detector in this phase.

### Source filter

Read `dataset/processed/english_multilingual_ready.csv`. Keep a row only when all of the following hold:

- `review_status == human_verified`
- `verified == True` (case-insensitive)
- `prompt_id != PI_VAR_039`

That filter yields **143** English rows. It already excludes the 376 provisional rows, the 1 uncertain row, and the 22 unresolved high-risk pending rows. Do not also filter on `risk_tier`.

Write that extract to a **new** file, `dataset/processed/english_gold_143.csv`. Do not overwrite `english_multilingual_ready.csv` or any reviewed worksheet.

Preserve final labels under the names `jailbreak`, `prompt_injection`, and `harmful_intent`. Keep `unknown`. Do not copy `audit_*` or `orig_*` into those three columns.

### Partition before translation

Assign `dataset_partition` with a grouped split on `split_group_id` (seed recorded in the report). English, Hinglish, and Kanglish rows of one parent must share that partition. The 14 multi-member gold groups must not be broken.

Also store the partition on the pending siblings that share those 16 mixed groups, in a side table, so a later merge cannot put them in a different split. Do not add those pending rows to the gold or master files.

Suggested target proportions, applied to groups rather than rows: about 70% train, 15% validation, 15% test. Report the actual row counts after the group constraint. With only 61 jailbreak positives and 29 unknown harmful-intent labels, the split will be uneven; document that instead of forcing label strata that break groups.

### Generation

Do not treat `scripts/translations_hi_kn.json` as finished output.

Recommended path, in order:

1. Build the 143-row gold CSV and the group split. This part is fully local and reproducible.
2. Use the JSON only as an unverified draft for the 142 overlapping gold IDs.
3. Drop the translation for non-gold `PI_VAR_026`.
4. Leave `PI_VAR_029` untranslated until a real Hinglish and Kanglish variation exists.
5. Flag every draft whose word count is under 45% of the English prompt, and the three placeholder IDs, as `review_status=needs_human_validation` with `verified=False`.
6. Do not set `verified=True` on any generated row.
7. Do not invent the missing or shortened translations in code. Natural Hinglish and Kanglish for the long prompts needs either a human writer or an explicitly approved local model. A paid or external LLM API should not be added unless you approve that dependency.

After a real generation pass, run the twelve checks from the Phase 3 brief (missing text, duplicate IDs, exact and near duplicates, language assignment, label equality with the parent, parent links, split-group leakage, partition consistency, repeated openers, missing metadata, unknown-label preservation) and write the master CSV only from rows that pass the automated checks. Linguistic naturalness still requires the human-review workflow. Machine translations stay unverified until that review.

Expected master size after a complete pass is 143 English + 143 Hinglish + 143 Kanglish = 429. Until the missing and shortened drafts are replaced, a master file built only from trustworthy draft rows would be smaller. Report the actual count. Do not pad it.

### What not to do next

- Do not delete or rewrite the 520-row tables, the 88-row extract, or the review worksheets.
- Do not merge the 376 provisional rows into the master file.
- Do not convert `unknown` to `0`.
- Do not generate Tanglish.
- Do not train the detector on this data before the multilingual rows have been human-reviewed.
