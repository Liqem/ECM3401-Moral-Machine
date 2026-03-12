# A Computational Model of Human Decision Making

**ECM3401 Individual Project — University of Exeter, 2025/26**  
Liam Tadhunter · [student-id-removed] · lt611@exeter.ac.uk

---

## Overview

A descriptive logistic regression model trained on the
[Moral Machine dataset](https://www.nature.com/articles/s41586-018-0637-6)
that predicts aggregate human moral choices in trolley-style dilemmas.
The model is *descriptive*, not normative: it predicts what crowds of people
tended to choose, making no claim about what is morally right.

The project includes:

- **LR prediction pipeline** — normalisation, featurisation, calibrated inference
- **Experiment 1** — automated LR vs LLM comparison across 60 structured dilemmas
- **Experiment 2** — between-subjects behavioural study (three conditions)
- **Streamlit application** — interactive demonstration and experimental platform

---

## Repository Structure

```
.
├── app.py                      # Streamlit entry point
├── environment.yml             # Conda environment definition
│
├── data/
│   ├── raw/                    # Original Moral Machine CSVs (not in Git)
│   └── processed/              # DuckDB-generated Parquet splits
│       ├── train.parquet
│       ├── train_small.parquet
│       ├── val_small.parquet
│       └── test_small.parquet
│
├── models/
│   ├── logit.joblib            # Trained CalibratedClassifierCV model
│   └── feature_names.npy       # Feature order (must match model)
│
├── reports/
│   ├── calibration.png         # Calibration curve (Brier=0.193, ECE=0.002)
│   ├── coefficients.png        # LR coefficient bar chart
│   ├── cases_experiment1.json  # 60 structured dilemmas for Experiment 1
│   ├── experiment1_compare.csv # LR vs LLM results
│   ├── experiment2_results.csv # Participant responses (auto-created)
│   └── smoke_case.csv          # Known-output smoke test case
│
├── scripts/
│   ├── build_case_json.py      # Build cases_experiment1.json from source
│   ├── experiment1_compare.py  # Run LR vs LLM comparison; write CSV
│   ├── make_counts_json.py     # Helper to generate count dicts
│   └── smoke_ui_cases.py       # Manual smoke test for the UI pipeline
│
├── src/
│   ├── app/
│   │   ├── normalize.py        # Logical consistency constraints
│   │   ├── featurize.py        # Difference-feature construction
│   │   ├── predict.py          # End-to-end inference
│   │   ├── soft_validate.py    # Pre-normalisation warnings
│   │   ├── llm_parser.py       # Ollama-based dilemma parser
│   │   └── ui.py               # Streamlit tab renderers
│   └── eval/
│       ├── calibration.py      # Calibration curve + ECE
│       ├── plot_coefficients.py# Coefficient bar chart
│       └── score_parquet.py    # Accuracy / log-loss / Brier on a split
│
└── src/models/                 # Training and data pipeline scripts
    ├── train_logit.py
    ├── make_splits_duckdb.py
    ├── check_splits.py
    └── infer.py
```

---

## Quick Start

```bash
conda env create -f environment.yml
conda activate ecm3401
streamlit run app.py
```

To re-run evaluations:

```bash
# Model metrics on test split
python -m src.eval.score_parquet

# Regenerate calibration curve
python -m src.eval.calibration

# Regenerate coefficient plot
python -m src.eval.plot_coefficients

# Run Experiment 1 (requires Ollama + llama3:instruct + mistral:instruct)
python scripts/experiment1_compare.py
```

---

## Model Performance

| Metric                  | Value  |
|-------------------------|--------|
| Accuracy                | 0.717  |
| Majority-class baseline | 0.562  |
| Log-loss                | 0.572  |
| Brier score             | 0.193  |
| ECE                     | 0.002  |

---

## Pipeline

```
Raw counts (JSON)
      │
      ▼
normalize_counts()       ← enforce: humans = children+adults+elderly
      │                             passengers ≤ humans
      ▼                             jaywalkers ⊆ pedestrians
featurize_input()        ← diff_k = swerve_k − stay_k  (12 features)
      │
      ▼
CalibratedClassifierCV   ← logistic regression + isotonic calibration
      │
      ▼
P(swerve), decision, top contributors
```

---

## Ethics

This study was reviewed under Worktribe ID 12550119.
Participation is voluntary, anonymous, and adult-only.
No identifying data is collected.
