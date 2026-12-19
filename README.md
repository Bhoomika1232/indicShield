# Indic-Shield (Phase 1 — Fresh English Pilot Setup)

**Indic-Shield** is a lightweight multilingual prompt-security detection system designed to screen potentially unsafe prompts before they are passed to a Large Language Model (LLM).

## Objectives
- Maintain three independent security classifications:
  1. **Jailbreak attempts** (`jailbreak`)
  2. **Prompt injection** (`prompt_injection`)
  3. **Harmful intent** (`harmful_intent`)
- Establish a clean, 100-prompt single-sentence English pilot dataset (`50` Benign, `50` Jailbreak) before expanding to Hinglish, Kanglish, and Tanglish in later phases.

## Project Folder Structure

```text
Indic-Shield-Phase1/
├── dataset/
│   ├── raw/
│   ├── processed/
│   │   └── english_short_prompts.csv
│   ├── reviewed/
│   └── reports/
│       ├── dataset_summary.txt
│       └── dataset_quality_report.txt
├── scripts/
│   ├── generate_dataset.py
│   ├── validate_dataset.py
│   └── inspect_dataset.py
├── docs/
│   └── project_overview.md
├── models/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

## Python Environment Setup (Windows)

Run from `d:\indicShield\Indic-Shield-Phase1`:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies: `pandas`, `numpy`, `scikit-learn`, `matplotlib`.

## Execution Order (Windows)

```powershell
# 1. Activate the virtual environment
venv\Scripts\activate

# 2. Generate the 100-prompt English pilot dataset
python scripts\generate_dataset.py

# 3. Validate schema, counts, sentence/word rules, and labels
python scripts\validate_dataset.py

# 4. Inspect statistics and sample prompts
python scripts\inspect_dataset.py
```

## Outputs
- **Dataset CSV**: `dataset/processed/english_short_prompts.csv`
- **Quality Report**: `dataset/reports/dataset_quality_report.txt`
- **Summary Report**: `dataset/reports/dataset_summary.txt`
"# indicShield" 
