# A Computational Model of Human Decision Making

![CI](https://github.com/Liqem/moral-machine-calibrated-model/actions/workflows/ci.yml/badge.svg)

**Undergraduate dissertation, BSc Computer Science, University of Exeter, 2025/26**
Liam Tadhunter · University of Exeter, BSc Computer Science

---

## Overview

A descriptive logistic regression model trained on the
[Moral Machine dataset](https://www.nature.com/articles/s41586-018-0637-6)
(40M+ judgements) that predicts aggregate human moral choices in
trolley-style dilemmas. The model is *descriptive*, not normative: it
predicts what crowds of people tended to choose, making no claim about
what is morally right.

The project includes:

- **LR prediction pipeline** - normalisation, featurisation, calibrated
  logistic regression (accuracy 0.717, ECE = 0.002)
- **Experiment 1** - automated comparison of LR predictions against two
  locally-hosted LLMs (llama3:instruct, mistral:instruct) across 60
  structured dilemmas
- **Experiment 2** - between-subjects behavioural study testing whether
  exposure to model predictions shifts participant moral choices
  (three conditions, N = 18 after manipulation check exclusion)
- **Streamlit application** - interactive demonstration and experimental
  platform

---

## Screenshots

**Dilemma predictor** (preset case, prediction and normalised counts)

![Dilemma predictor](docs/screenshots/predictor.png)

**Experiment 1 dashboard** (llama3:instruct vs the logistic regression)

![Experiment 1 dashboard](docs/screenshots/experiment1_dashboard.png)

---

## Repository Structure

```
.
├── app.py                          # Streamlit entry point (3 tabs)
├── environment.yml                 # Conda environment definition
├── analyse_experiment2.py          # Experiment 2 analysis (with MC filter)
├── analyse_experiment2_gee.py      # GEE cluster-aware analysis (§5.3.3)
├── bootstrap_metrics.py            # Bootstrap CIs for model metrics
├── ablation_study.py               # Ablation: remove occupation features
├── compare_intercept.py            # Intercept bias comparison
│
├── data/
│   └── processed/                  # DuckDB-generated Parquet splits
│       ├── train.parquet           # Training data (~340k rows)
│       ├── train_small.parquet     # Smaller training subset
│       ├── test_small.parquet      # Test split (used for all evaluation)
│       └── val_small.parquet       # Validation split
│
├── models/
│   ├── logit.joblib                # Pre-trained CalibratedClassifierCV model
│   └── feature_names.npy           # Feature order (12 features)
│
├── reports/                        # All generated outputs
│   ├── calibration.png             # Calibration curve
│   ├── coefficients.png            # LR coefficient bar chart
│   ├── bootstrap_metrics.csv       # Accuracy/ECE with 95% CIs
│   ├── bootstrap_distributions.png
│   ├── ablation_results.csv        # Full vs ablated model comparison
│   ├── ablation_coefs.png          # Side-by-side coefficient charts
│   ├── ablation_calibration.png
│   ├── intercept_comparison.csv    # fit_intercept=True vs False
│   ├── intercept_calibration.png
│   ├── intercept_symmetric.png
│   ├── cases_experiment1.csv       # 60 dilemma texts
│   ├── cases_experiment1.json      # 60 dilemmas with structured counts
│   ├── experiment1_compare.csv     # LR vs LLM decisions (60 cases)
│   ├── smoke_case.csv              # Known-output smoke test fixture
│   ├── experiment2_condition_summary.csv
│   ├── experiment2_statistics.json
│   ├── experiment2_exclusion_log.txt
│   ├── experiment2_agreement_plot.png
│
├── scripts/
│   ├── build_cases_json.py         # Build cases JSON from CSV
│   ├── experiment1_compare.py      # Run LR vs LLM comparison
│   ├── make_counts_json.py         # Helper for count dictionaries
│   └── smoke_ui_cases.py           # Manual smoke test
│
├── src/
│   ├── app/
│   │   ├── normalize.py            # 4 logical consistency constraints
│   │   ├── featurize.py            # 12-dimensional difference vector
│   │   ├── predict.py              # End-to-end inference
│   │   ├── soft_validate.py        # Pre-normalisation warnings
│   │   ├── llm_parser.py           # Ollama-based natural language parser
│   │   └── ui.py                   # Streamlit tab renderers
│   ├── eval/
│   │   ├── score_parquet.py        # Accuracy / log-loss / Brier scorer
│   │   ├── calibration.py          # Calibration curve + ECE
│   │   └── plot_coefficients.py    # Coefficient bar chart
│   ├── ingest/
│   │   └── moral_machine_duckdb.py # DuckDB streaming loader
│   └── models/
│       ├── train_logit.py          # Model training script
│       ├── make_splits_duckdb.py   # DuckDB data splitting
│       └── check_splits.py        # Split verification
│
├── tests/                          # Unit tests (§6.1)
│   ├── test_normalize.py           # 4 clamping invariants
│   └── test_featurize.py           # Difference-vector encoding
│
└── docs/                           # Supporting documentation
    ├── PIS.pdf                     # Participant Information Sheet
    ├── consent_form.pdf            # Consent form (Worktribe-approved)
    ├── debrief.pdf                 # Debrief sheet
    └── ai_prompts_log.md           # AI use log (required by spec)
```

---

## Setup

### 1. Create the conda environment

```bash
conda env create -f environment.yml
conda activate ecm3401
```

### 2. Data

Neither the raw Moral Machine dataset nor the processed Parquet splits are
included in this repository (the dataset is not mine to redistribute).
The pre-trained model is in `models/logit.joblib`, so the app and the
unit tests run without any data. Model-evaluation scripts need the
splits, which you can regenerate from the public dataset as below.

**Experiment 2 participant data is not published.** Participants were
told their responses would be used for academic research and reported in
anonymised form, so only aggregate outputs are included
(`reports/experiment2_condition_summary.csv`,
`experiment2_statistics.json`, `experiment2_gee.json`, the agreement plot
and the exclusion log). `analyse_experiment2.py` therefore cannot be
re-run from this repository.

**To regenerate from raw data** (optional):

1. Download the Moral Machine dataset from
   [osf.io/3hvt2](https://osf.io/3hvt2/) and place the CSV files in
   `data/raw/`.
2. Generate Parquet splits:
   ```bash
   python -m src.models.make_splits_duckdb
   ```
3. Retrain the model (optional):
   ```bash
   python -m src.models.train_logit data/processed/train.parquet
   ```

---

## Running the Application

```bash
streamlit run app.py
```

Three-tab interface:

- **Tab 1 - Dilemma Predictor**: select a preset case or paste JSON
  counts, then view the model's decision, probability, and top feature
  contributors.
- **Tab 2 - Experiment 1 Dashboard**: browse the 60-case LR vs LLM
  comparison with agreement metrics.
- **Tab 3 - Experiment 2**: the participant study flow (demographics,
  consent, 10 dilemmas, manipulation check, feedback).

---

## Reproducing Analysis Outputs

Each script is independent and can be run in any order. The pre-trained
model ('models/logit.joblib') and Parquet splits must be present.

### Model evaluation

```bash
python -m src.eval.score_parquet               # Accuracy, log-loss, Brier
python -m src.eval.calibration                 # calibration.png
python -m src.eval.plot_coefficients           # coefficients.png
```

### Bootstrap confidence intervals (~2 min)

```bash
python bootstrap_metrics.py
```

### Ablation study (~3 min)

```bash
python ablation_study.py
```

### Intercept comparison (~3 min)

```bash
python compare_intercept.py
```

### Experiment 1

```bash
python scripts/experiment1_compare.py
```

Requires [Ollama](https://ollama.ai/) with 'llama3:instruct' and
'mistral:instruct' pulled locally. The output
'reports/experiment1_compare.csv' is included so this step can be skipped.

### Experiment 2 analysis (needs the unpublished raw data)

```bash
python analyse_experiment2.py
```

This script documents the analysis and needs the raw participant files,
which are not in this repository. It applies four documented exclusions (deduplication, pre-fix
session, zero-diff cases, manipulation check failures) and produces
session summaries, condition summaries, Fisher's exact test results,
an agreement plot, and an exclusion audit log.

### Experiment 2 cluster-aware analysis (GEE, needs the unpublished raw data)

```bash
python analyse_experiment2_gee.py
```

Reproduces the GEE log-odds contrasts cited in §5.3.3 of the dissertation.
Uses session_id as the clustering variable with an exchangeable working
correlation structure and cluster-robust standard errors. Outputs to
`reports/experiment2_gee.json`.

### Unit tests

```bash
pytest tests/
```

Runs 19 tests covering the four normalisation invariants documented in
§6.1 (passenger overflow, humans recomputation, jaywalker overflow, zero
totals) and the difference-vector featurisation schema.

---

## Model Performance

| Metric                  | Value | 95% CI            |
|-------------------------|-------|--------------------|
| Accuracy                | 0.717 | [0.715, 0.718]     |
| Majority-class baseline | 0.541 | ---                |
| Log-loss                | 0.572 | [0.570, 0.573]     |
| Brier score             | 0.193 | [0.193, 0.194]     |
| ECE                     | 0.002 | [0.002, 0.004]     |

---

## Key Findings

**1. A simple, interpretable model captures a lot of aggregate moral preference.**
A calibrated logistic regression on 12 difference features predicts the
majority choice in Moral Machine dilemmas with 71.7% accuracy (95% CI
71.5 to 71.8%) against a 54.1% majority-class baseline, and is very well
calibrated (ECE 0.002).

**2. Occupation features add almost nothing.**
Removing the three occupation features (9 features left) changes accuracy
by under 0.1 percentage points (71.6% vs 71.7%), so the model's signal
comes from the core dilemma attributes rather than the occupation of those involved.

**3. Local LLMs disagree with the model, and with each other.**
On 60 structured dilemmas, llama3:instruct agreed with the logistic
regression on 37 of the 56 cases it answered validly, and mistral:instruct
on 22 of 60.

**4. No detectable effect of showing model advice on participants' choices (small pilot).**
In a between-subjects study (control vs LR advice vs LLM advice, 18
participants and 180 responses after exclusions), agreement with the
model's prediction was 71% for control, 65% for LR advice and 64% for LLM
advice. A cluster-aware GEE analysis found no significant difference from
control (LR advice: log-odds -0.30, p = 0.41; LLM advice: -0.34, p = 0.63).
The study is underpowered, so this is an absence of evidence rather than
evidence of no effect.

---

## Ethics

Approved under Worktribe ID 12550119. Participation is voluntary,
anonymous, and restricted to adults aged 18+. No identifying data is
collected. Raw participant data is stored on University of Exeter systems and is not published here.

---

## What I Learned

- **Calibration matters as much as accuracy.** I evaluated with log-loss,
  Brier score and expected calibration error, not just accuracy, and
  checked the effect of the intercept term on calibration.
- **Keep the LLM out of the decision path.** I used the LLM only as a
  parser from free text to a fixed schema, and kept the decision in an
  auditable model. Validation rules (normalisation constraints, covered by
  unit tests) catch bad parses.
- **Small studies need careful, honest analysis.** With 18 participants I
  moved from response-level tests to cluster-aware GEE, documented every
  exclusion in an audit log, and reported the null result with its limits.
- **Research ethics shapes engineering.** Working to an approved
  participant information sheet meant treating raw participant data as
  something not to publish, and designing the repo around that.
- **Reproducibility takes work.** Pinned environments, tracked model
  artefacts, scripted data splits and tests made the results re-runnable.

---

## Licence

Code: MIT, see [LICENSE](LICENSE).

Data: the [Moral Machine dataset](https://osf.io/3hvt2/) is released by its authors under
CC BY 4.0. It is not included in this repository, and the trained model in
`models/` was derived from it. If you use the data or the model, please cite:

> Awad, E., Dsouza, S., Kim, R., Schulz, J., Henrich, J., Shariff, A., Bonnefon, J.-F., &
> Rahwan, I. (2018). The Moral Machine experiment. *Nature*, 563(7729), 59-64.
> https://doi.org/10.1038/s41586-018-0637-6

---

## AI Use

A log of all AI prompts used during this project is provided in
'docs/ai_prompts_log.md' in accordance with the University of Exeter's
policy on responsible use of generative AI.