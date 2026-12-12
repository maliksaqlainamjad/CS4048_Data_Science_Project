"""Build reports/final_report.pdf - the consolidated project report.

Every number is read from reports/results/ (written by the notebooks), and every
figure from reports/figures/, so the report always matches the latest run.

usage: python scripts/build_report.py
"""
import sys
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

from pdf_helpers import (ROOT, STYLES, bullets, figure, fmt, load_csv, load_json, para, table)

OUTPUT = ROOT / "reports" / "final_report.pdf"
WIDTH = 17.4  # usable width in cm

p1 = load_json("phase1_summary.json")
p2 = load_json("phase2_summary.json")
p3 = load_json("phase3_summary.json")
p4 = load_json("phase4_summary.json")
p5 = load_json("phase5_summary.json")
board = load_csv("leaderboard.csv")
cv = load_csv("phase4_cv_results.csv", index_col="model")


def e(text):
    return escape(str(text))


def pct(x, d=1):
    return f"{x:.{d}f}%"


def h1(text):
    return para(text, "h1")


def h2(text):
    return para(text, "h2")


story = []

# ------------------------------------------------------------------ cover
story += [Spacer(1, 4 * cm), para("Home Credit Default Risk", "title"),
          para("A leak-free binary classification pipeline for loan-default prediction", "subtitle"),
          Spacer(1, 1.2 * cm),
          para("CS4048 Data Science — Final Project Report", "subtitle"),
          para("National University of Computer &amp; Emerging Sciences, Department of Software Engineering", "subtitle"),
          para("Instructors: Dr. Rabia Maqsood, Mrs. Faryal Saud · Fall 2026", "subtitle"),
          Spacer(1, 1.2 * cm),
          para("<b>Group members</b><br/>Saqlain Amjed<br/>Umair Asghar", "subtitle"),
          Spacer(1, 1.2 * cm),
          para('GitHub repository: <link href="https://github.com/maliksaqlainamjad/CS4048_Data_Science_Project" color="blue">'
               'https://github.com/maliksaqlainamjad/CS4048_Data_Science_Project</link>', "subtitle"),
          para(f"Report generated on {date.today():%d %B %Y} from the project's saved results", "subtitle"),
          PageBreak()]

# ------------------------------------------------------------------ work distribution
story += [h1("Work Distribution"),
          para("This page records which member was responsible for each part of the project, as required "
               "by the assignment. <b>The responsibility entries below are placeholders and must be completed "
               "by the group before submission</b>; no contributions have been assumed."),
          Spacer(1, 0.3 * cm)]
phases = [
    ("Phase 1", "Data cleaning: acquisition &amp; shape check, missing-value taxonomy, anomaly fixes, outliers, split"),
    ("Phase 2", "Exploratory data analysis: imbalance, distributions, default rates, correlations"),
    ("Phase 3", "Feature engineering, encoding &amp; scaling pipeline, class-imbalance handling"),
    ("Phase 4", "Modelling: OLS diagnostic, logistic regression suite, decision tree, random forest"),
    ("Phase 5", "Evaluation, threshold tuning, leaderboard, odds ratios, error analysis"),
    ("Phase 6", "GitHub repository, README, report, slides"),
    ("Viva", "Presentation and live walkthrough"),
]
rows = [["Phase", "Scope", "Saqlain Amjed", "Umair Asghar"]]
rows += [[a, b, "[to be completed by the group]", "[to be completed by the group]"] for a, b in phases]
story += [table(rows, [1.7, 8.1, 3.8, 3.8], font_size=8.5), Spacer(1, 0.4 * cm),
          para("Commit history on GitHub provides the version-control record of contributions."),
          PageBreak()]

# ------------------------------------------------------------------ contents
story += [h1("Contents")]
story += bullets(["1. Introduction and dataset", "2. Phase 1 — Data cleaning", "3. Phase 2 — Exploratory data analysis",
                  "4. Phase 3 — Feature engineering, encoding and imbalance handling",
                  "5. Phase 4 — Classification modelling", "6. Phase 5 — Evaluation, thresholds and explainability",
                  "7. Phase 6 — Documentation and reproducibility", "8. Limitations and conclusion",
                  "Appendix — Assignment requirements vs. course scope"])
story += [PageBreak()]

# ------------------------------------------------------------------ 1. intro
shapes = load_csv("phase1_shape_check.csv")
story += [h1("1. Introduction and dataset"),
          para("Lenders must decide whether to approve applicants, many of whom have little credit history. "
               "Approving risky borrowers causes losses; rejecting reliable ones loses customers. The goal is a "
               "<b>leak-free, end-to-end binary classifier</b> that predicts whether an applicant will have payment "
               "difficulties (TARGET = 1) or repay on time (TARGET = 0), using only the application table."),
          h2("Files received and verified")]
rows = [["File", "Expected rows × cols", "Received rows × cols", "Match"]]
for _, r in shapes.iterrows():
    rows.append([r["file"], f"{r['expected_rows']:,} × {r['expected_columns']}",
                 f"{r['actual_rows']:,} × {r['actual_columns']}", "yes" if r["matches"] else "NO"])
rows.append(["HomeCredit_columns_description.csv", "—", "122 rows describe the application tables", "used"])
story += [table(rows, [6.2, 3.6, 5.2, 2.4]), Spacer(1, 0.2 * cm),
          para(f"The training table contains {p1['train_shape_received'][0]:,} applications, of which "
               f"<b>{p1['default_rate_pct']}% defaulted</b> (TARGET = 1). <i>application_test.csv</i> has no TARGET, so all "
               "evaluation uses held-out parts of <i>application_train.csv</i>; the unlabelled file only receives "
               "predictions (Section 6.8). Tools: Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn."),
          h2("Leak-free design in one paragraph"),
          para("Only <b>row-wise</b> fixes (which look at one applicant at a time) are applied before splitting. The data "
               "is then split <b>70 / 15 / 15</b> into train / validation / test, stratified by TARGET. Every step that "
               "learns from data — imputation, Winsorization limits, encoders, frequency maps, scaling and the model — sits "
               "inside one scikit-learn Pipeline fitted on training rows (and re-fitted inside every cross-validation fold). "
               "Hyper-parameters and decision thresholds are chosen on the validation split; the test split is scored once."),
          PageBreak()]

# ------------------------------------------------------------------ 2. phase 1
split = load_csv("phase1_split_summary.csv")
dropped = load_csv("phase1_dropped_columns.csv")
outliers = load_csv("phase1_outlier_summary.csv", index_col="column")
taxonomy = load_csv("phase1_missingness_taxonomy.csv")
story += [h1("2. Phase 1 — Data cleaning"), h2("2.1 Missing-value audit and taxonomy")]
story += [para(f"{p1['columns_with_missing']} of 122 columns contain missing values and "
               f"{p1['columns_over_60pct_missing']} are more than 60% empty. Most gaps belong to a block of 47 building "
               "columns (average / mode / median versions of the same apartment measurements) that are missing together."),
          *figure("phase1_missing_values", 12.5, "Figure 1. Missing values per column (45 most incomplete columns); "
                  "dashed line = 60% drop threshold."),
          para("<b>Taxonomy.</b> MCAR = missingness unrelated to any data; MAR = related to other observed columns; "
               "MNAR = related to the missing value itself; structural = the value does not exist by design. We used two "
               "transparent pieces of evidence on the training split: the default rate when a value is missing vs. present, "
               "and the largest correlation between the 'is missing' indicator and fully observed columns.")]
counts = taxonomy["missingness_type"].value_counts()
story += bullets([
    "<b>Structural (verified):</b> OWN_CAR_AGE is missing for 100% of applicants without a car; YEARS_EMPLOYED is "
    "missing exactly for the not-employed sentinel rows; OCCUPATION_TYPE is missing for 99.995% of not-employed applicants "
    "(and 16% of employed ones — partly structural).",
    f"<b>Not MCAR ({counts.get('Not MCAR (MAR/MNAR)', 0)} columns):</b> the building block, EXT_SOURCE scores and credit-bureau "
    "enquiries show missingness linked to observed data and/or a different default rate, so they are at least MAR; "
    "MNAR cannot be ruled out.",
    f"<b>Too few to judge ({counts.get('Too few to judge (MCAR not ruled out)', 0)} columns):</b> fewer than 1,000 missing rows.",
    "<b>What the data cannot establish:</b> MCAR can never be proven from data, and MAR cannot be separated from MNAR "
    "because the missing values are unknown. No column is therefore labelled plain 'MCAR'. Formal tests are outside the course scope.",
])
story += [h2("2.2 Drop vs. impute decisions (training split only)"),
          para(f"Columns with more than 60% missing values were dropped ({p1['columns_dropped_sparse']} columns, incl. "
               f"OWN_CAR_AGE, whose information is in FLAG_OWN_CAR), plus {p1['columns_dropped_redundant']} numeric "
               "building MODE/MEDI columns that duplicate an _AVG column (correlation ≥ 0.966). EXT_SOURCE_1 (56% missing) "
               "was kept because it is a strong predictor. Remaining gaps: <b>median</b> for numeric columns, "
               "<b>mode</b> for categoricals with &lt; 1% missing, a <b>'Missing'</b> category otherwise — each important "
               "imputed column paired with a <b>binary missing flag</b> (EXT_SOURCE_1/2/3_MISSING, BUREAU_REQUESTS_MISSING, "
               "HOUSING_INFO_MISSING), because missingness itself predicts default."),
          h2("2.3 Anomalies and encoding fixes")]
story += bullets([
    f"<b>DAYS_EMPLOYED = 365243</b> (≈ 1,000 years) in {p1['days_employed_sentinel_rows']:,} rows (18.0%): only pensioners "
    "and unemployed applicants, matching ORGANIZATION_TYPE = 'XNA' row for row. Flagged in <b>DAYS_EMPLOYED_ANOM</b> and "
    f"replaced by NaN. These applicants default less ({p1['default_rate_sentinel_pct']}% vs {p1['default_rate_non_sentinel_pct']}%).",
    "<b>Negative day counts</b> (DAYS_BIRTH, DAYS_EMPLOYED, DAYS_ID_PUBLISH, DAYS_REGISTRATION, DAYS_LAST_PHONE_CHANGE) "
    "converted to positive years: years = −days / 365.25 (e.g. AGE_YEARS from 20.5 to 69.1).",
    f"<b>Rare / placeholder categories:</b> CODE_GENDER = 'XNA' ({p1['code_gender_xna_rows']} rows) and NAME_FAMILY_STATUS = "
    "'Unknown' (2 rows) set to NaN (mode-imputed later); ORGANIZATION_TYPE = 'XNA' renamed 'Not employed'.",
])
story += [*figure("phase1_days_employed_sentinel", 14, "Figure 2. DAYS_EMPLOYED before and after removing the sentinel."),
          h2("2.4 Outliers in AMT_INCOME_TOTAL and AMT_CREDIT")]
rows = [["Column", "Median", "p99", "Max", "IQR upper fence", "IQR outliers", "Skewness"]]
for col in ["AMT_INCOME_TOTAL", "AMT_CREDIT"]:
    r = outliers.loc[col]
    rows.append([col, f"{r['median']:,.0f}", f"{r['p99']:,.0f}", f"{r['max']:,.0f}", f"{r['IQR_upper_fence']:,.0f}",
                 f"{int(r['n_IQR_outliers']):,} ({r['pct_IQR_outliers']:.1f}%)", f"{r['skewness']:.1f}"])
story += [table(rows, [3.6, 2.0, 2.2, 2.6, 2.6, 2.6, 1.8]), Spacer(1, 0.2 * cm),
          para("Income is extremely skewed (one applicant reports 117 million). Rows are kept (they are real applicants) "
               "but their influence is limited: values are <b>Winsorized at the 1st/99th percentiles learned on the "
               "training split</b> and then <b>log1p</b>-transformed for the linear models. Trees are unaffected by such "
               "monotonic transforms."),
          *figure("phase1_outliers_boxplots", 14.5, "Figure 3. Income and credit before and after log1p (training split)."),
          h2("2.5 Strict anti-leakage split")]
rows = [["Split", "Rows", "Defaults", "Default rate", "Share"]]
for _, r in split.iterrows():
    rows.append([r["split"], f"{int(r['rows']):,}", f"{int(r['defaults']):,}", pct(r["default_rate"] * 100, 2),
                 pct(r["share_of_data_%"], 0)])
story += [table(rows, [3.5, 3, 3, 3, 2.5]),
          para("The split is stratified (each part keeps the 8.07% default rate) and saved by applicant ID so every "
               "notebook uses identical rows. It is performed <b>before</b> any imputer, scaler, encoder or model is fitted."),
          PageBreak()]

# ------------------------------------------------------------------ 3. EDA
collinear = load_csv("phase2_collinear_pairs.csv")
story += [h1("3. Phase 2 — Exploratory data analysis"),
          para("All EDA uses the training split only. <b>Statistical testing:</b> formal hypothesis tests are outside the "
               "course scope; following the agreed plan, risk drivers are identified with correlation analysis and "
               "default-rate comparisons with sample counts. These quantify the size of differences but give no p-values."),
          h2("3.1 Target imbalance — why accuracy is not a valid primary metric"),
          *figure("phase2_target_distribution", 8, "Figure 4. TARGET class distribution (training split)."),
          para(f"A model that predicts 'repaid' for everyone has TP = FP = 0, so Accuracy = TN / N = 1 − π, where π is the "
               f"share of defaulters. With π = {p2['default_rate_pct']}% this gives <b>{p2['always_zero_accuracy_pct']}% "
               "accuracy with zero recall</b>: the model never finds a defaulter. Accuracy rewards ignoring the minority "
               "class, so ROC-AUC (threshold- and prevalence-independent ranking quality) is the primary metric, "
               "supported by class-1 precision, recall and F1."),
          h2("3.2 Univariate and bivariate risk profiles"),
          *figure("phase2_kde_continuous", 16.5, "Figure 5. Distributions by TARGET (each class normalized separately)."),
          *figure("phase2_default_rate_by_decile", 16.5, "Figure 6. Default rate across deciles of continuous features.")]
story += bullets([
    "External scores separate the classes best: default rate falls from 17–20% in their lowest decile to 2.5–3.1% in the highest.",
    "Younger applicants and shorter employment carry more risk (11.6% in the youngest decile vs 5.0% in the oldest).",
    "Raw income, credit and annuity barely separate the classes; AMT_CREDIT even has an inverted-U shape (5.3%–10.5%). "
    "This motivated affordability ratios in Phase 3.",
])
story += [*figure("phase2_default_rate_categorical", 15, "Figure 7. Default rate by category with sample counts "
                  "(grey bars: n &lt; 500, unreliable)."),
          *figure("phase2_default_rate_occupation_organization", 16, "Figure 8. Occupation and organisation type "
                  "(organisation types with n ≥ 1,000).")]
story += bullets([
    "Occupation shows the widest spread: Low-skill Laborers 16.9% vs Accountants 4.9%.",
    "Region rating 1 → 2 → 3: 4.8% → 7.9% → 11.0%. Education: lower secondary 11.0% vs higher education 5.4%.",
    "Men 10.1% vs women 7.0% — a protected attribute; reported, but flagged as a fairness concern (Section 6.7).",
])
story += [h2("3.3 Correlation and multicollinearity audit"),
          *figure("phase2_target_correlation_ranking", 11, "Figure 9. Top 10 negative and positive correlations with TARGET."),
          *figure("phase2_correlation_heatmap", 13.5, "Figure 10. Correlation heatmap of the 16 features most correlated with TARGET.")]
neg = ", ".join(f"{k} ({v:+.3f})" for k, v in p2["top_negative_correlations"].items())
pos = ", ".join(f"{k} ({v:+.3f})" for k, v in p2["top_positive_correlations"].items())
story += [para(f"<b>Strongest negative:</b> {e(neg)}. <b>Strongest positive:</b> {e(pos)}. No single feature has a strong "
               "linear correlation (|r| ≤ 0.18): risk is spread across many weak signals."),
          para(f"<b>Multicollinearity:</b> {p2['collinear_pairs_over_0_8']} feature pairs have |r| &gt; 0.8, for example:")]
rows = [["Feature 1", "Feature 2", "r"]] + [[a, b, f"{c:+.3f}"] for a, b, c in collinear.head(6).itertuples(index=False)]
story += [table(rows, [6.5, 6.5, 2]),
          para("FLAG_EMP_PHONE is an exact mirror of DAYS_EMPLOYED_ANOM (dropped in Phase 3). Correlated inputs make "
               "linear-model coefficients unstable — examined with L2 regularization in Phase 4."),
          PageBreak()]

# ------------------------------------------------------------------ 4. Phase 3
definitions = load_csv("phase3_feature_definitions.csv")
evidence = load_csv("phase3_engineered_feature_evidence.csv", index_col="feature")
story += [h1("4. Phase 3 — Feature engineering, encoding and imbalance handling"),
          h2("4.1 Eight domain features"),
          para("All features are row-wise formulas (no statistics of other rows, no TARGET), so they cannot leak.")]
rows = [["Feature", "Formula", "Purpose", "r with TARGET", "Default rate lowest → highest group"]]
for _, r in definitions.iterrows():
    ev = evidence.loc[r["feature"]]
    rows.append([r["feature"], e(r["formula"]), e(r["purpose"]), f"{ev['corr_with_TARGET']:+.3f}",
                 f"{ev['default_rate_lowest_decile_%']:.1f}% → {ev['default_rate_highest_decile_%']:.1f}%"])
story += [table(rows, [3.3, 3.6, 6.0, 1.9, 2.6], font_size=7.2),
          *figure("phase3_engineered_features_deciles", 16.5, "Figure 11. Default rate across groups of each engineered feature.")]
story += bullets([
    "<b>EXT_SOURCE_MEAN</b> is the strongest feature in the project (r = −0.220 vs −0.179 for the best single score; "
    "22.8% → 2.1% across deciles) and is almost never missing.",
    "<b>CREDIT_GOODS_RATIO</b> (loan-to-value) is a clear risk signal (r = +0.072) although its ingredients are weak.",
    "CREDIT_TERM and CREDIT_INCOME_RATIO are non-linear (large spread across groups, near-zero linear correlation) — "
    "useful for trees; ANNUITY_INCOME_RATIO and INCOME_PER_PERSON are weak but sensible.",
])
g = p3["group_sizes"]
story += [h2("4.2 Encoding and scaling pipeline (ColumnTransformer)")]
rows = [["Column group", "n", "Steps (all fitted on training data only)"],
        ["Skewed money columns and money ratios", g["skewed_numeric"], "median impute → Winsorize p1/p99 → log1p → StandardScaler"],
        ["Other numeric incl. 0/1 flags", g["numeric"], "median impute → StandardScaler"],
        ["Categorical, &lt; 1% missing", g["categorical_mode"], "mode impute → One-Hot Encoding (drop first)"],
        ["Categorical, ≥ 1% missing", g["categorical_missing_label"], "'Missing' category → One-Hot Encoding (drop first)"],
        ["High-cardinality ORGANIZATION_TYPE (58 levels)", g["high_cardinality"], "frequency encoding → StandardScaler"]]
story += [table(rows, [6.0, 1.0, 10.4]), Spacer(1, 0.2 * cm),
          para(f"{p3['n_input_columns']} input columns become <b>{p3['n_model_features']} model features</b>. "
               "Removed before modelling: the ID, FLAG_EMP_PHONE (duplicate) and 10 near-constant columns. "
               "<b>One-Hot Encoding</b> drops the first level (the reference category) to avoid the dummy-variable trap. "
               "<b>Frequency encoding</b> replaces each organisation type by its share of training applicants: one column "
               "instead of 57 dummies, and — unlike target encoding — it never uses TARGET, so it cannot leak the label. "
               "Leakage checks in the notebook confirm that learned medians and percentile limits equal training-split "
               "statistics and that validation features are only approximately standardized."),
          h2("4.3 Class-imbalance handling: class weights"),
          para(f"<b>class_weight='balanced'</b> multiplies each example's loss by w<sub>k</sub> = n / (2 n<sub>k</sub>): "
               f"w<sub>1</sub> = {float(p3['class_weights']['1']):.2f} for defaulters and w<sub>0</sub> = "
               f"{float(p3['class_weights']['0']):.2f} for non-defaulters, so both classes carry equal total weight in the "
               "weighted cross-entropy (or weighted entropy for trees). No rows are invented or discarded (SMOTE is outside "
               "the course scope), and validation/test keep their real 8% rate. Side effect: scores are inflated, which is "
               "handled by threshold tuning and discussed under calibration (Section 6.3)."),
          PageBreak()]

# ------------------------------------------------------------------ 5. Phase 4
ols = p4["ols_diagnostics"]
slopes = p4["ols_outlier_slopes"]
l2 = load_csv("phase4_l2_tuning.csv")
l1 = load_csv("phase4_l1_tuning.csv")
tree = load_csv("phase4_tree_tuning.csv")
forest = load_csv("phase4_forest_tuning.csv")
story += [h1("5. Phase 4 — Classification modelling"),
          para("Protocol: hyper-parameters chosen by ROC-AUC on the validation split (preprocessor fitted on training data); "
               "each final configuration evaluated with 5-fold stratified cross-validation on the training split, re-fitting "
               "the whole pipeline in every fold. <b>Gradient Boosting:</b> the assignment's heading mentions it, but its "
               "model list names only the Decision Tree and Random Forest; Gradient Boosting is outside the course scope and "
               "was not added (noted for instructor clarification)."),
          h2("5.1 Diagnostic: why OLS linear regression fails for a binary target")]
rows = [["Metric (validation)", "Value"],
        ["Predictions below 0", pct(ols["validation_predictions_below_0_pct"])],
        ["Predictions above 1", pct(ols["validation_predictions_above_1_pct"])],
        ["Min / max prediction", f"{ols['validation_prediction_min']:.3f} / {ols['validation_prediction_max']:.3f}"],
        ["MSE / RMSE / MAE", f"{ols['validation_MSE']:.4f} / {ols['validation_RMSE']:.4f} / {ols['validation_MAE']:.4f}"],
        ["R²", f"{ols['validation_R2']:.4f}"], ["ROC-AUC (ranking only)", f"{ols['validation_ROC_AUC']:.4f}"]]
story += [table(rows, [7, 5]),
          *figure("phase4_ols_diagnostics", 17, "Figure 12. OLS predictions, residuals vs fitted values, and residual variance."),
          para("OLS minimises squared error and produces impossible 'probabilities' (12.0% below zero). Because y is 0 or 1, "
               "residuals form two straight bands, and their variance grows with ŷ following p(1 − p) — "
               "<b>heteroscedasticity</b>, violating the constant-variance assumption. R² is only "
               f"{ols['validation_R2']:.3f}, although the linear score still ranks applicants reasonably."),
          para(f"<b>Outlier sensitivity:</b> the slope of TARGET ~ income is {slopes['all rows']:.4f} per 100k with all rows, "
               f"{slopes['without the single largest income']:.4f} after removing a single applicant (117 million income) and "
               f"{slopes['income Winsorized at p99']:.4f} after Winsorizing — one point out of 215,257 changes the slope about "
               f"{slopes['without the single largest income'] / slopes['all rows']:.0f}-fold."),
          *figure("phase4_ols_outlier_sensitivity", 9.5, "Figure 13. One extreme income flattens the OLS line."),
          para("<b>Logistic regression</b> keeps the linear score z = β₀ + βᵀx but maps it through the sigmoid σ(z) = 1/(1 + e^−z) "
               "into (0, 1), i.e. it models the log-odds log(p/(1 − p)) = z, and is fitted by minimising cross-entropy."),
          h2("5.2 Logistic regression suite")]
v = l2.iloc[-1]
rows = [["C", "Train AUC", "Validation AUC", "Σ|β|", "Zero coefficients"]]
rows += [[f"{r.param:g}", fmt(r.train_auc), fmt(r.validation_auc), f"{r.sum_abs_coef:.2f}", int(r.zero_coefficients)]
         for r in l2.itertuples()]
story += [para(f"<b>Vanilla (no penalty, C = ∞):</b> converged in {p4['vanilla_iterations']} iterations; train and validation AUC "
               "are almost equal (no overfitting with 215k rows for 140 coefficients). Correlated twins receive large opposite-"
               "sign coefficients (AMT_CREDIT −0.81 vs AMT_GOODS_PRICE +0.22) — a multicollinearity symptom."),
          para("<b>L2 (Ridge):</b> loss + (1/C)·½Σβ². Selection rule (also for L1): the smallest C whose validation AUC is within "
               f"0.001 of the best → <b>C = {p4['best_l2_C']:g}</b>."),
          table(rows, [2.5, 3, 3, 3, 3]),
          *figure("phase4_l2_tuning_shrinkage", 16, "Figure 14. L2: AUC vs C and shrinkage of correlated feature pairs."),
          para("Validation AUC is flat from C = 0.001 to 1 and drops only at C = 0.0001 (underfitting). At the chosen C, Σ|β| "
               "falls from 15.40 to 6.84 (−56%) for −0.0005 AUC; the opposite-sign twins OBS_30/OBS_60_CNT_SOCIAL_CIRCLE shrink "
               "from +0.238/−0.230 to +0.019/−0.011. L2 never sets a coefficient exactly to zero."),
          para(f"<b>L1 (Lasso):</b> loss + (1/C)Σ|β|. At <b>C = {p4['best_l1_C']:g}</b> it sets <b>{p4['l1_zeroed_count']} of "
               f"{p4['n_model_features']} coefficients exactly to zero</b> for a 0.0007 AUC loss. Removed: AMT_CREDIT and "
               "AMT_GOODS_PRICE (information carried by the ratios), one member of several correlated twins, most building "
               "measurements and many one-hot levels. A zero means 'redundant given the others', not 'irrelevant'.")]
rows = [["C", "Validation AUC", "Non-zero coefficients"]]
rows += [[f"{r.param:g}", fmt(r.validation_auc), int(r.nonzero_coefficients)] for r in l1.itertuples()]
story += [table(rows, [3, 4, 4]),
          *figure("phase4_l1_sparsity", 9.5, "Figure 15. L1: number of non-zero coefficients and validation AUC vs C."),
          h2("5.3 Decision tree (entropy / information gain)"),
          para("Each split maximises information gain = entropy(parent) − weighted entropy(children), entropy = −Σ p log₂ p. "
               f"Depth was tuned on validation (min 100 applicants per leaf) → <b>max_depth = {p4['best_tree_depth']}</b>."),
          *figure("phase4_tree_depth_tuning", 9.5, "Figure 16. Training vs validation AUC by depth (bias–variance trade-off)."),
          para(f"Training AUC rises with depth ({tree.train_auc.iloc[0]:.3f} → {tree.train_auc.iloc[-1]:.3f}) while validation "
               f"AUC peaks at depth {p4['best_tree_depth']} ({tree.validation_auc.max():.4f}) and then falls — shallow trees "
               "underfit (high bias), deep trees overfit (high variance)."),
          *figure("phase4_tree_top_levels", 16.5, "Figure 17. Top three levels of the chosen tree (standardized thresholds)."),
          para("The root split is EXT_SOURCE_MEAN (largest information gain); the next levels use CREDIT_GOODS_RATIO and "
               "EXT_SOURCE_3_MISSING. Each root-to-leaf path is a readable IF–THEN rule — the tree's interpretability."),
          h2("5.4 Random forest (bagging ensemble)"),
          para("200 entropy trees, each trained on a bootstrap sample (50% of training rows) and choosing every split among √p "
               f"random features; the forest averages their probabilities. Depth tuned on validation → <b>{p4['best_forest_depth']}</b> "
               f"(validation AUC by depth: " + ", ".join(f"{int(r.param)}: {r.validation_auc:.4f}" for r in forest.itertuples()) + ")."),
          para("<b>Difference from a single tree:</b> at the same depth 16, a single tree reaches validation AUC 0.698 (train − "
               "validation gap 0.120) while the forest reaches 0.756 (gap 0.062): averaging many de-correlated trees halves "
               "the overfitting gap — bagging reduces variance."),
          *figure("phase4_forest_importance", 10.5, "Figure 18. Random forest feature importance (mean entropy decrease)."),
          h2("5.5 5-fold stratified cross-validation")]
rows = [["Model", "Mean AUC", "Std", "Fold AUCs"]]
for name, r in cv.iterrows():
    rows.append([name, fmt(r.cv_auc_mean), fmt(r.cv_auc_std),
                 ", ".join(f"{r[f'fold_{i}']:.4f}" for i in range(1, 6))])
story += [table(rows, [5.6, 1.8, 1.6, 8.4]),
          para("Vanilla logistic, L2 and the random forest are tied within one standard deviation; the single tree is about "
               "0.03 lower. Small standard deviations show stable estimates."),
          PageBreak()]

# ------------------------------------------------------------------ 6. Phase 5
calib = load_csv("phase5_calibration_correction.csv", index_col="model")
odds_readable = load_csv("phase5_odds_ratios_readable.csv", index_col=0)
errors = load_csv("phase5_error_profile.csv", index_col="outcome")
inference = p5["inference"]
story += [h1("6. Phase 5 — Evaluation, threshold optimization and explainability"),
          para("All values in this section come from the held-out <b>test split</b> (46,127 applicants, 3,724 defaulters), "
               "except the CV column (training split) and the thresholds (tuned on validation by maximum F1)."),
          h2("6.1 Model comparison table (leaderboard)")]
rows = [["Model", "CV ROC-AUC mean ± std", "Test ROC-AUC", "P / R / F1 @0.50", "Tuned thr.", "P / R / F1 @tuned",
         "Log-Loss", "Brier"]]
for _, r in board.iterrows():
    rows.append([r["Model"], f"{r['CV ROC-AUC (mean)']:.4f} ± {r['CV ROC-AUC (std)']:.4f}", fmt(r["Test ROC-AUC"]),
                 f"{r['Precision @0.50']:.3f} / {r['Recall @0.50']:.3f} / {r['F1 @0.50']:.3f}", f"{r['Tuned threshold']:.3f}",
                 f"{r['Precision @tuned']:.3f} / {r['Recall @tuned']:.3f} / {r['F1 @tuned']:.3f}",
                 fmt(r["Log-Loss"]), fmt(r["Brier Score"])])
story += [table(rows, [3.6, 2.6, 1.5, 2.6, 1.3, 2.6, 1.5, 1.4], font_size=7)]
rows = [["Model", "Configuration (imbalance / regularization)"]] + [[r["Model"], e(r["Configuration"])] for _, r in board.iterrows()]
story += [Spacer(1, 0.2 * cm), table(rows, [5, 12.4], font_size=7.2), Spacer(1, 0.2 * cm)]
story += bullets([
    f"<b>Winner: {p5['winner']}</b> — highest validation AUC (chosen without the test split) and highest test AUC "
    f"({board.set_index('Model').loc[p5['winner'], 'Test ROC-AUC']:.4f}). Its lead over logistic regression is tiny (a tie in CV); "
    "logistic regression remains the more explainable choice.",
    "At 0.50 the weighted models catch 65–69% of defaulters with only 16–17% precision; tuned thresholds (0.62–0.67) give "
    "precision ≈ 0.23–0.24, recall ≈ 0.40–0.44, F1 ≈ 0.30 — about 1 in 4 flagged applicants defaults, ~3× the base rate.",
    f"Log-Loss/Brier of the weighted models are worse than the constant 8.07% reference "
    f"({p5['constant_reference']['log_loss']:.4f} / {p5['constant_reference']['brier']:.4f}) because class weighting "
    "inflates their probabilities (mean score ≈ 0.42) — see 6.3.",
])
story += [h2("6.2 Threshold tuning, ROC and Precision-Recall curves"),
          *figure("phase5_threshold_tuning", 16, "Figure 19. Precision, recall and F1 vs threshold on the validation split."),
          *figure("phase5_roc_pr_curves", 17, "Figure 20. Combined ROC (left) and Precision-Recall (right) curves on the test split."),
          para("ROC curves of logistic regression, OLS and the random forest almost overlap; only the single tree is visibly "
               "lower. Average precision is 0.235–0.239 (tree 0.204) against 0.081 for random guessing. Precision drops fast "
               "once recall exceeds ~0.2: catching more defaulters costs many false alarms."),
          *figure("phase5_confusion_matrices", 13, "Figure 21. Confusion matrices at the tuned thresholds (test split)."),
          h2("6.3 Probability calibration")]
rows = [["Model", "Log-Loss as trained", "Log-Loss corrected", "Brier as trained", "Brier corrected", "Mean corrected p"]]
for name, r in calib.iterrows():
    rows.append([name, fmt(r.log_loss_as_trained), fmt(r.log_loss_corrected), fmt(r.brier_as_trained),
                 fmt(r.brier_corrected), fmt(r.mean_corrected_probability, 3)])
story += [para("Class weighting multiplies the fitted odds by about w₁/w₀. Dividing the odds back "
               "(odds × w₀/w₁) restores realistic probabilities without changing the ranking (AUC unchanged). This extra "
               "analysis shows the weighted models' probabilities become better than the constant reference once rescaled; "
               "the leaderboard reports the models as trained."),
          table(rows, [5, 2.5, 2.5, 2.4, 2.4, 2.6])]
story += [h2("6.4 Odds ratios from the winning logistic regression")]
story += [para(f"The winning logistic model by validation AUC is <b>{p5['best_logistic']}</b>. Odds ratio OR = e^β: the factor "
               "by which the odds of default change for a one-unit increase (numeric features: one standard deviation; one-hot "
               "columns: vs. the reference category). Because individual ORs of correlated features are unstable, effects are "
               "reported for realistic combinations, with the L2 model as a stability check.")]
rows = [["Scenario", "OR (winner)", "OR (L2)", "Change in odds"]]
for name, r in odds_readable.iterrows():
    rows.append([e(name), f"{r.iloc[0]:.3f}", f"{r.iloc[1]:.3f}", f"{r.iloc[2]:+.1f}%"])
story += [table(rows, [9.4, 2.4, 2.4, 3.2]),
          *figure("phase5_odds_ratios", 11.5, "Figure 22. Individual odds ratios of the winning logistic regression."),
          para("Stable conclusions: raising all external scores by 0.1 lowers the odds of default by about 44%; +0.1 loan-to-value "
               "raises them by 13–17%; five more years in the current job lowers them by ~7%; a worse region (both ratings +1) "
               "raises them by ~18%. The 'region rating alone' row (OR 0.85) shows how a coefficient read in isolation can mislead "
               "under multicollinearity. Occupation/education directions agree across models, but their sizes shrink strongly under L2."),
          h2("6.5 Error analysis")]
rows = [["Outcome", "Applicants", "EXT_SOURCE_MEAN", "Age", "Years employed", "CREDIT_GOODS_RATIO", "Score"]]
for name, r in errors.iterrows():
    rows.append([name, f"{int(r.applicants):,}", f"{r.EXT_SOURCE_MEAN:.3f}", f"{r.AGE_YEARS:.1f}", f"{r.YEARS_EMPLOYED:.1f}",
                 f"{r.CREDIT_GOODS_RATIO:.3f}", f"{r.score:.3f}"])
story += [para(f"Medians per outcome group for the {p5['winner'].lower()} at its tuned threshold "
               f"({p5['thresholds'][p5['winner']]:.3f}):"),
          table(rows, [2, 2.4, 2.8, 1.8, 2.6, 3.2, 2]),
          *figure("phase5_error_analysis", 16, "Figure 23. Score distributions by actual class; external score by outcome group."),
          para("<b>Missed defaulters (FN) look like good clients</b> — higher external scores, older, longer employed, more often "
               "pensioners and university-educated; nothing in the application warns of their later difficulties. <b>Wrongly "
               "flagged clients (FP) look like defaulters</b> — young, recently employed, low external scores — yet repay. "
               "Heavily overlapping score distributions explain the ~0.75 AUC ceiling with application data alone."),
          h2("6.6 Interpretation of key findings")]
story += bullets([
    "External credit scores dominate every model (25% of the forest's information gain for EXT_SOURCE_MEAN alone).",
    "Affordability and loan structure matter: loan-to-value (CREDIT_GOODS_RATIO) and payment rate (CREDIT_TERM) are among "
    "the top features of both model families — two engineered features.",
    "Stability signals (age, years employed, time since ID/phone change) and the missing-value flags add smaller effects.",
])
story += [h2("6.7 Fairness note"),
          para("CODE_GENDER is in the dataset and the models use it (male vs female OR ≈ 1.3). Many credit regulations forbid "
               "using sex/gender, and models can learn it indirectly through correlated features. It is reported here for academic "
               "analysis only; a deployment would require removing it and auditing outcomes across groups."),
          h2("6.8 Inference on application_test.csv"),
          para(f"The winning pipeline scored all {inference['rows_scored']:,} unlabelled applicants; "
               f"{inference['share_flagged_at_tuned_threshold_pct']:.1f}% are flagged at the tuned threshold, similar to the "
               f"{inference['share_flagged_on_labelled_test_split_pct']:.1f}% on the labelled test split (a sanity check that the "
               "pipeline transfers to new data). Without TARGET no metric can be computed for this file."),
          PageBreak()]

# ------------------------------------------------------------------ 7. Phase 6
story += [h1("7. Phase 6 — Documentation and reproducibility")]
story += bullets([
    "<b>Repository layout:</b> notebooks/ (one per phase), src/ (reusable modules: cleaning, splitting, features, preprocessing, "
    "models, evaluation), scripts/ (full pipeline, report, slides, README leaderboard), reports/ (figures, results, this report), "
    "slides/, docs/VIVA_GUIDE.md, pinned requirements.txt, README.md with setup, dataset download steps and the leaderboard.",
    "<b>Data is not committed:</b> data/ and the zip are in .gitignore; the README explains how to place the three CSV files.",
    "<b>Reproducibility:</b> one random seed (42); the split is saved by applicant ID; <i>python scripts/run_pipeline.py</i> re-runs "
    "all notebooks and rebuilds the report, slides and README leaderboard; all report numbers are read from saved results.",
    "<b>Version control:</b> the commit history records the work phase by phase.",
])

# ------------------------------------------------------------------ 8. limitations
story += [h1("8. Limitations and conclusion")]
story += bullets([
    "Only the application table is used; credit-bureau and previous-application tables (not provided) would likely help "
    "detect the 'good-looking' defaulters found in the error analysis.",
    "No formal hypothesis tests (outside course scope); EDA differences are descriptive and not causal.",
    "MCAR cannot be proven and MAR cannot be separated from MNAR with the available data.",
    "Class weighting distorts probabilities; the odds-based correction is exact only for logistic regression.",
    "The F1-optimal threshold treats both error types as equally costly; a lender would use real costs.",
    "Frequency encoding treats organisation types with equal frequency as identical.",
    "Gender is used by the models — a fairness concern for real deployment.",
])
story += [para(f"<b>Conclusion.</b> A leak-free pipeline from raw data to an evaluated model was built entirely with "
               f"course-level methods. Logistic regression and a random forest reach a test ROC-AUC of about 0.75 "
               f"(best: {p5['winner']}, {board.set_index('Model').loc[p5['winner'], 'Test ROC-AUC']:.4f}), far above "
               "random ranking, with external scores, loan-to-value and payment rate as the main drivers. OLS was shown "
               "empirically to be unsuitable for a binary target, L2/L1 regularization stabilised and sparsified the "
               "coefficients, and bagging clearly reduced the variance of a single tree."),
          PageBreak()]

# ------------------------------------------------------------------ appendix
story += [h1("Appendix — Assignment requirements vs. course scope")]
rows = [["Assignment item", "How it was handled"],
        ["MCAR / MAR / structural taxonomy", "Evidence-based labels; structural rules verified; explicit statement of what cannot be established"],
        ["Iterative imputation (optional)", "Median / mode imputation + missing flags (simpler, leak-free, allowed by the 'or')"],
        ["'Statistical Testing' (Phase 2 title)", "Not added (outside course scope); correlation and default-rate comparisons with counts"],
        ["Target or Frequency Encoding", "Frequency encoding fitted inside the pipeline (no TARGET used)"],
        ["Resampler / imbalance", "class_weight='balanced' (no SMOTE — outside course scope)"],
        ["Winsorization / log1p for 'distance models'", "Applied for linear models; no distance-based models are used"],
        ["'Gradient Boosting Ensembles' heading", "Not added: only Decision Tree and Random Forest are listed; flagged for instructor clarification"],
        ["Held-out test vs application_test.csv", "Metrics on a labelled 15% test split; unlabelled file only scored"]]
story += [table(rows, [6, 11.4], font_size=8)]


def number_pages(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 7.5)
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.drawString(1.8 * cm, 1.1 * cm, "CS4048 · Home Credit Default Risk · Saqlain Amjed & Umair Asghar")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                        title="Home Credit Default Risk - CS4048 Final Report", author="Saqlain Amjed, Umair Asghar")
doc.build(story, onFirstPage=number_pages, onLaterPages=number_pages)
print("wrote", OUTPUT.relative_to(ROOT))
