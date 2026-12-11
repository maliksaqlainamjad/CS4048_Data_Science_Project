# Home Credit Default Risk — CS4048 Data Science Final Project

An end-to-end, **leak-free binary classification pipeline** that predicts whether a loan
applicant will have payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`),
built on the Home Credit `application_train.csv` table (307,511 applications, 122 columns).

**Group members:** Saqlain Amjed · Umair Asghar
**Course:** CS4048 Data Science, FAST-NUCES, Fall 2026

---

## Final model leaderboard

Primary metric: ROC-AUC. CV = 5-fold stratified cross-validation on the training split
(full pipeline re-fitted per fold). All other columns are measured once on the held-out
**test split** (15 % of the labelled data). Thresholds were tuned on the **validation split**
(maximum F1) and then applied unchanged to the test split. P / R / F1 refer to class 1 (default).

<!-- LEADERBOARD_START -->
| Model | CV ROC-AUC (mean ± std) | Test ROC-AUC | P / R / F1 @0.50 | Tuned thr. | P / R / F1 @tuned | Log-Loss | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression - vanilla | 0.7489 ± 0.0015 | 0.7535 | 0.163 / 0.687 / 0.263 | 0.665 | 0.237 / 0.415 / 0.302 | 0.5900 | 0.2018 |
| Random Forest | 0.7488 ± 0.0014 | 0.7553 | 0.171 / 0.652 / 0.270 | 0.624 | 0.244 / 0.397 / 0.303 | 0.5671 | 0.1913 |
| Logistic Regression - L2 | 0.7486 ± 0.0015 | 0.7526 | 0.162 / 0.683 / 0.262 | 0.656 | 0.232 / 0.423 / 0.300 | 0.5909 | 0.2022 |
| Logistic Regression - L1 | 0.7479 ± 0.0015 | 0.7518 | 0.161 / 0.685 / 0.261 | 0.646 | 0.227 / 0.437 / 0.298 | 0.5931 | 0.2032 |
| OLS Linear Regression (diagnostic) | 0.7478 ± 0.0017 | 0.7520 | 0.000 / 0.000 / 0.000 | 0.150 | 0.225 / 0.459 / 0.302 | 0.2661 | 0.0690 |
| Decision Tree | 0.7192 ± 0.0026 | 0.7274 | 0.155 / 0.656 / 0.251 | 0.625 | 0.197 / 0.488 / 0.281 | 0.6041 | 0.2058 |
<!-- LEADERBOARD_END -->

Model configurations, the full metric table and all figures are in
[`reports/results/leaderboard.csv`](reports/results/leaderboard.csv),
[`reports/final_report.pdf`](reports/final_report.pdf) and
[`notebooks/05_evaluation_explainability.ipynb`](notebooks/05_evaluation_explainability.ipynb).

---

## Project structure

```
├── data/                      (git-ignored — see "Dataset download")
│   ├── raw/                   the three CSV files from GCR
│   └── processed/             cleaned datasets, split assignment, predictions, saved models
├── notebooks/
│   ├── 01_data_cleaning.ipynb              Phase 1
│   ├── 02_eda.ipynb                        Phase 2
│   ├── 03_feature_engineering.ipynb        Phase 3
│   ├── 04_modeling.ipynb                   Phase 4
│   └── 05_evaluation_explainability.ipynb  Phase 5
├── src/                       reusable modules imported by the notebooks
│   ├── config.py              paths, random seed, thresholds
│   ├── data_loading.py        loading + shape verification
│   ├── cleaning.py            Phase 1 fixes, missingness taxonomy, Winsorizer
│   ├── splitting.py           stratified 70/15/15 split
│   ├── eda.py                 default-rate tables, correlations
│   ├── features.py            8 engineered features, column removal
│   ├── preprocessing.py       ColumnTransformer, frequency encoder, class weights
│   ├── modelling_data.py      builds model-ready train/validation/test sets
│   ├── models.py              OLS, logistic (vanilla/L2/L1), tree, forest, CV
│   ├── evaluation.py          metrics, threshold tuning, leaderboard
│   └── plotting.py            shared figure style
├── scripts/
│   ├── run_pipeline.py        re-runs all notebooks + builds report and slides
│   ├── build_report.py        generates reports/final_report.pdf
│   ├── build_slides.py        generates slides/viva_slides.pdf
│   └── update_readme.py       copies the leaderboard into this README
├── reports/
│   ├── figures/               every chart used in the notebooks, report and slides
│   ├── results/               CSV/JSON outputs of every phase (incl. leaderboard)
│   └── final_report.pdf       consolidated report (Work Distribution page first)
├── slides/viva_slides.pdf     presentation for the viva
├── docs/VIVA_GUIDE.md         beginner-friendly explanation of every step
├── requirements.txt           pinned package versions
└── README.md
```

## Setup

Tested with **Python 3.14** on Windows 10 (versions pinned in `requirements.txt`).

```bash
git clone <this-repository-url>
cd CS4048_Data_Science_Project
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install notebook          # optional: to open the notebooks interactively
```

## Dataset download

The raw data is **not** committed (it is ~190 MB and `data/` is in `.gitignore`).

1. Download `home-credit-default-risk.zip` from the course Google Classroom (GCR).
2. Extract these three files into `data/raw/` (ignore `__MACOSX/` and `.DS_Store`):
   ```
   data/raw/application_train.csv               (307,511 rows x 122 columns)
   data/raw/application_test.csv                (48,744 rows x 121 columns)
   data/raw/HomeCredit_columns_description.csv  (data dictionary)
   ```
3. Notebook 01 verifies these shapes automatically.

## How to run

Run everything (about 25–30 minutes on a 4-core laptop; the random forest is the slowest part):

```bash
python scripts/run_pipeline.py
```

Or open the notebooks in order (`01` → `05`); each one saves its outputs for the next.
To rebuild only the report, slides and README leaderboard from existing results:

```bash
python scripts/run_pipeline.py --docs
```

## Methodology in brief

| Phase | What was done |
|---|---|
| 1. Data cleaning | shape check; missing-value audit for every column with a cautious structural / MCAR / MAR taxonomy; `DAYS_EMPLOYED == 365243` → `DAYS_EMPLOYED_ANOM` flag + NaN; negative day counts → positive years; `XNA` categories fixed; IQR/percentile outlier analysis; train-only drop decisions; **stratified 70/15/15 split before fitting anything** |
| 2. EDA | class imbalance and why accuracy fails; KDE distributions; decile default-rate curves; default-rate bar charts with sample counts; target-correlation ranking, heatmap and multicollinearity audit (descriptive comparisons — no hypothesis tests, by design) |
| 3. Features & encoding | 8 domain features (credit/income, annuity/income, payment rate, loan-to-value, employment/age, income per person, mean external score, document count); `ColumnTransformer` with median/mode imputation, p1/p99 Winsorization + log1p, One-Hot Encoding, frequency encoding for `ORGANIZATION_TYPE`, `StandardScaler`; `class_weight="balanced"` for imbalance |
| 4. Modelling | OLS diagnostic (out-of-range predictions, heteroscedastic residuals, outlier sensitivity); vanilla, L2 and L1 logistic regression; entropy decision tree; random forest — hyper-parameters tuned on validation, 5-fold stratified CV |
| 5. Evaluation | leaderboard (CV AUC mean ± std, test AUC, P/R/F1 at 0.50 and tuned threshold, Log-Loss, Brier); combined ROC and PR curves; odds ratios; error analysis; scores for `application_test.csv` |

**Leakage safeguards:** only row-wise fixes happen before the split; every learned step
(imputation, Winsorization limits, encoders, frequency maps, scaler, model) lives in one
scikit-learn `Pipeline` fitted on training rows; hyper-parameters and thresholds are chosen
on the validation split; the test split is scored once.

**Scope notes:** only techniques from the CS4048 course are used (linear/logistic regression,
regularization, decision trees, bagging/random forest). The assignment heading mentions
"Gradient Boosting" but lists only the Decision Tree and Random Forest; Gradient Boosting was
therefore not added (noted for instructor clarification).

## Reproducibility

* One random seed (`42`) for the split, cross-validation folds and all models.
* The split is saved by applicant ID in `data/processed/split_assignment.csv`.
* All numbers in the report, slides and this README are read from `reports/results/`.
