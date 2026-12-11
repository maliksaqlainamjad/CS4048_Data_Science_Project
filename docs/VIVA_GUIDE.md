# Viva Guide — Home Credit Default Risk

This guide explains the project from first principles, so that either group member can answer any question in the viva. For each phase it covers:

1. **Concept**: the idea in plain words.
2. **Maths**: the formula, where there is one.
3. **Code**: where it lives in the repository.
4. **Our result**: the actual number from our run, taken from `reports/results/`.
5. **How to say it**: a short answer you can give out loud.

Practice questions are at the end.

> Every number here comes from the saved results. If you re-run the pipeline with different settings, check the numbers again in `reports/results/*.json`.

---

## 0. The big picture in one minute

* **Problem.** A lender wants to know, before approving a loan, whether the applicant will have payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`). This is **binary classification**.
* **Data.** `application_train.csv` has 307,511 applicants and 122 columns. `application_test.csv` has 48,744 applicants and no TARGET, so we can only make predictions for it, never measure them.
* **Imbalance.** Only **8.07%** of applicants defaulted.
* **Pipeline.**
  1. Clean the data.
  2. Explore it (EDA).
  3. Engineer features.
  4. Train six models, all within the course scope.
  5. Tune them on a validation split.
  6. Score them **once** on a held-out test split.
  7. Explain the winner.
* **Result.**
  * The random forest scored test ROC-AUC **0.7553**.
  * Plain logistic regression scored **0.7535**, which is practically a tie and far easier to explain.
  * A single decision tree scored 0.7274.

### The repository in one picture

```
notebooks/01 … 05     one notebook per phase (the story, with outputs and interpretations)
src/                  reusable Python functions the notebooks import
scripts/              run_pipeline.py, build_report.py, build_slides.py, update_readme.py
reports/figures/      every chart        reports/results/   every number (CSV / JSON)
data/                 not in Git: raw/ (Kaggle CSVs) and processed/ (cleaned data, split, models)
```

---

## 1. Phase 1 — Data cleaning (`notebooks/01_data_cleaning.ipynb`, `src/cleaning.py`, `src/splitting.py`)

### 1.1 Shape check
**Concept.** Before anything else, we confirm that we received the files we expected. The training file has 307,511 × 122 and the test file 48,744 × 121; the test file is one column short because it has no TARGET.

**Code.** `data_loading.verify_shapes` compares the received shapes with `config.EXPECTED_SHAPES`.

### 1.2 Missing values: MCAR, MAR and MNAR
**Concept.**
* **MCAR** (Missing Completely At Random): whether a value is missing has nothing to do with any data.
* **MAR** (Missing At Random): missingness depends on *other observed* columns.
* **MNAR** (Missing Not At Random): missingness depends on the *missing value itself*.
* **Structural**: the value cannot exist. For example, car age is missing for someone without a car.

**What we did.** For each column we measured two pieces of evidence on the training split:
* how much the default rate differs between missing and present rows;
* the strongest correlation between the "is missing" indicator and the other columns.

`cleaning.label_missingness` turns that evidence into these labels:
* **Structural (verified)**: OWN_CAR_AGE, YEARS_EMPLOYED and OCCUPATION_TYPE are linked to car ownership or the unemployment sentinel.
* **Not MCAR (MAR/MNAR)**: 55 columns. Missingness is clearly linked to other data or to the default rate.
* **Too few to judge (MCAR not ruled out)**: 12 columns with fewer than 1,000 missing rows.

**Key honesty point.** MCAR can never be *proven* from data, and MAR cannot be separated from MNAR because we never see the missing values. That is why no column is labelled plain "MCAR".

**Our result.** 67 of 122 columns have missing values. 17 of them are more than 60% empty.

**How to say it:** "We didn't guess MCAR or MAR. We tested evidence and only claimed what the data supports."

### 1.3 Drop vs impute
* We **drop** the 17 columns that are more than 60% missing. The exception is EXT_SOURCE_1, which is 56% missing and is still a strong predictor, so we keep it.
* We also drop 18 redundant building MODE/MEDI columns, which correlate with their _AVG versions at r ≥ 0.966.
* Everything else is **imputed** later, inside the pipeline:
  * median for numeric columns;
  * mode for categoricals with < 1% missing;
  * a "Missing" category otherwise.
* Important gaps also get a 0/1 **missing flag**, because missingness itself predicts default.

### 1.4 Anomalies
* **DAYS_EMPLOYED = 365243**, which is about 1,000 years, appears in **55,374** rows. These are pensioners and unemployed people.
  * Their default rate is **5.40%**, against **8.66%** for everyone else, so the information is valuable.
  * We keep it as the flag `DAYS_EMPLOYED_ANOM` and replace the fake number with NaN.
* **Negative day counts** become positive years: `years = −days / 365.25`.
* CODE_GENDER = 'XNA' (4 rows) and NAME_FAMILY_STATUS = 'Unknown' become NaN.

### 1.5 Outliers: IQR, Winsorization and log1p
**Maths.** IQR = Q3 − Q1. The upper fence is Q3 + 1.5·IQR, and values above it count as outliers.

**Our result.**
* Income has **9,894** IQR outliers in the training split. The maximum is **117,000,000**.
* Credit has **4,611** IQR outliers.

**What we did.** We keep the rows, because they are real people.
* **Winsorization** clips each value to the 1st–99th percentile of the *training* split. This is `PercentileClipper`, a small sklearn transformer we wrote.
* Then **log1p(x) = log(1 + x)** compresses the long right tail.
* Trees don't need either step: a split only cares about order.

### 1.6 The split (most important for leakage)
* **Stratified 70/15/15**: train has 215,257 rows; validation and test have 46,127 each. Every part keeps the 8.07% default rate.
* The split uses seed 42 and is saved by applicant ID in `data/processed/split_assignment.csv`, so every notebook uses the same rows.
* **Before the split** we only do *row-wise* fixes, such as the sentinel and days → years. Each uses only its own row, so they cannot leak.
* **Data leakage** means using information from validation or test rows while training. It makes scores look better than they are.

---

## 2. Phase 2 — EDA (`notebooks/02_eda.ipynb`, `src/eda.py`)

All EDA uses the **training split only**.

### 2.1 Class imbalance and why accuracy is misleading
A model that always says "repays" has TP = FP = 0. Its accuracy is

$$\text{Accuracy} = \frac{TN}{N} = 1 - \pi = 1 - 0.0807 = 91.93\%$$

That model finds **zero** defaulters. So we use **ROC-AUC**, which does not depend on a threshold or on the class prevalence. We support it with precision, recall and F1 for class 1.

### 2.2 Key findings
* **External scores** have the strongest correlations with TARGET:
  * EXT_SOURCE_3: −0.179
  * EXT_SOURCE_2: −0.157
  * EXT_SOURCE_1: −0.154

  Higher score means lower risk. The default rate falls from 17–20% in the lowest decile to 2.5–3.1% in the highest.
* **Age and employment.** Younger applicants and shorter employment carry more risk. Age correlates at −0.079 and years employed at −0.074.
* **Region rating** 1 → 2 → 3 gives default rates of 4.8% → 7.9% → 11.0%.
* **Occupation** has the widest spread: Low-skill Laborers 16.9% vs Accountants 4.9%.
* **Weak overall.** No single feature has |r| > 0.18, so risk is spread across many weak signals.

### 2.3 Multicollinearity
**14 pairs** have |r| > 0.8. For example, FLAG_EMP_PHONE vs DAYS_EMPLOYED_ANOM has r = −1.000 (an exact mirror), and the two social-circle counts have r = 0.998. Correlated inputs make linear coefficients **unstable**: the model can trade weight between twins. That is one reason we use L2 and L1 regularization.

### 2.4 No hypothesis tests (group decision)
Formal hypothesis tests are outside our course scope. Instead we report correlations and default-rate comparisons *with sample counts*. Groups with n < 500 are greyed out as unreliable. These comparisons describe differences but give no p-values, and we list that as a limitation.

---

## 3. Phase 3 — Feature engineering, encoding, imbalance (`notebooks/03_feature_engineering.ipynb`, `src/features.py`, `src/preprocessing.py`)

### 3.1 The 8 engineered features
Each one is a row-wise formula, so it cannot leak.

| Feature | Formula | Meaning |
|---|---|---|
| CREDIT_INCOME_RATIO | credit / income | how many years of income the loan represents |
| ANNUITY_INCOME_RATIO | annuity / income | share of income spent on repayments |
| CREDIT_TERM | annuity / credit | payment rate (1 / CREDIT_TERM ≈ loan length) |
| CREDIT_GOODS_RATIO | credit / goods price | loan-to-value (> 1: borrowing more than the item costs) |
| EMPLOYED_AGE_RATIO | years employed / age | job stability relative to age |
| INCOME_PER_PERSON | income / family members | financial pressure on the household |
| EXT_SOURCE_MEAN | mean of available EXT_SOURCE_1/2/3 | combined external score |
| DOCUMENT_COUNT | sum of FLAG_DOCUMENT_* | number of documents provided |

* **EXT_SOURCE_MEAN** is the strongest single feature (r = −0.220).
* **CREDIT_GOODS_RATIO** is a clear risk signal (r = +0.072) even though credit and goods price on their own are weak.

### 3.2 Removed columns
We remove:
* the ID;
* FLAG_EMP_PHONE, an exact duplicate of the sentinel flag;
* 10 near-constant columns (more than 99.9% one value), such as FLAG_MOBIL and several FLAG_DOCUMENT_* columns.

### 3.3 Encoding
* **One-Hot Encoding with `drop="first"`.** One 0/1 column per category, minus the reference category. Dropping one avoids the **dummy-variable trap**: if every category had a column, they would always add up to 1, which is perfect collinearity with the intercept. `handle_unknown="ignore"` means a category never seen in training becomes all zeros instead of crashing.
* **Frequency encoding** for ORGANIZATION_TYPE, which has 58 levels. Each organisation is replaced by its share of training applicants: one column instead of 57 dummies.
  * It never uses TARGET, unlike target encoding, which is outside the course scope.
  * So it cannot leak the label.
* **StandardScaler**: z = (x − mean) / std, with the mean and std from training. Scaling matters for regularized logistic regression, because the penalty must treat every coefficient on the same scale.

**Result:** 88 input columns become **140 model features**.

### 3.4 The pipeline (why it's leak-free)
Every learned step sits inside one `ColumnTransformer` inside one sklearn `Pipeline`. That covers the medians, modes, percentile limits, category lists, frequency maps and scaler means/stds. Calling `pipeline.fit(X_train, y_train)` learns them **from training rows only**. During cross-validation the whole pipeline is **re-fitted inside each fold**, so the held-out fold never influences preprocessing.

Five column groups (from `preprocessing.split_feature_groups`):

| Group | n | Steps |
|---|---|---|
| skewed money columns and ratios | 7 | median impute → Winsorize p1/p99 → log1p → scale |
| other numeric (incl. 0/1 flags) | 66 | median impute → scale |
| categorical, < 1% missing | 10 | mode impute → OHE |
| categorical, ≥ 1% missing | 4 | "Missing" category → OHE |
| ORGANIZATION_TYPE | 1 | frequency encode → scale |

### 3.5 Class imbalance: class weights
**Maths.** With `class_weight="balanced"`, each example's loss is multiplied by

$$w_k = \frac{n}{2\,n_k} \quad\Rightarrow\quad w_1 = 6.1937 \text{ (defaulters)},\; w_0 = 0.5439$$

* Both classes now carry equal *total* weight, so the model can't ignore defaulters.
* No rows are created or deleted. SMOTE is outside the course scope.
* Side effect: the scores come out inflated. We fix that with threshold tuning (5.2) and explain it under calibration (5.3).

---

## 4. Phase 4 — Modelling (`notebooks/04_modeling.ipynb`, `src/models.py`)

**Protocol.**
* Every model is `full_pipeline(preprocessor, estimator)`.
* Hyper-parameters are chosen by ROC-AUC on the **validation** split.
* Each final configuration is also scored with **5-fold stratified cross-validation** on the training split.

### 4.1 OLS linear regression (diagnostic: why it's the wrong tool)
**Maths.** OLS minimises the mean squared error

$$\text{MSE} = \frac{1}{n}\sum (y_i - \hat y_i)^2, \qquad \hat\beta = (X^TX)^{-1}X^Ty$$

**Our result (validation).**
* **12.0%** of predictions fall below 0, which is impossible for a probability.
* R² = **0.068**; MSE = 0.0692, RMSE = 0.2630, MAE = 0.1446.

**Why it fails.**
* Predictions are not bounded to [0, 1].
* The residuals form two straight bands, one for y = 0 and one for y = 1.
* The error variance is p(1 − p). It changes with the prediction, which is **heteroscedasticity** and breaks an OLS assumption.

**Outlier sensitivity.** In OLS of TARGET on income, the slope is −0.0002 with all rows and −0.0055 after removing **one** applicant: about a 27-fold change. Squared error gives extreme points enormous influence.

**But** it still *ranks* applicants (AUC 0.753), because the linear score is ordered roughly like the risk.

### 4.2 Logistic regression
**Maths.**
* Linear score: z = β₀ + βᵀx.
* Sigmoid: σ(z) = 1 / (1 + e^(−z)), which maps z into (0, 1).
* Equivalently, the **log-odds** are linear: log(p / (1 − p)) = z.
* Fitting minimises the (weighted) **cross-entropy / log-loss**:

$$L = -\frac{1}{n}\sum w_{y_i}\big[y_i\log p_i + (1-y_i)\log(1-p_i)\big]$$

**Vanilla (no penalty, `C = ∞`).**
* Converged in 127 iterations.
* Train and validation AUC are almost equal, so it doesn't overfit with 215k rows and 140 coefficients.
* Correlated twins get large opposite-sign coefficients, for example AMT_CREDIT −0.81 vs AMT_GOODS_PRICE +0.22.

**L2 / Ridge.**
* Adds (1/C)·½Σβ² to the loss. A smaller C means a stronger penalty, smaller coefficients, more bias and less variance.
* We chose **C = 0.001**, using the rule "the smallest C within 0.001 of the best validation AUC". That rule picks the simplest model that is practically as good.
* Σ|β| falls from 15.40 to 6.84 for only −0.0005 AUC.

**L1 / Lasso.**
* Adds (1/C)·Σ|β|. Its corners push coefficients to **exactly zero**, which is automatic feature selection.
* At **C = 0.005**, **66 of 140** coefficients are zero.
* A zero means "redundant given the others", not "irrelevant".

> sklearn 1.9 note: `penalty=` is deprecated. We use `C=np.inf` for no penalty, `l1_ratio=0` for L2, and `l1_ratio=1` with `solver="liblinear"` for L1.

### 4.3 Decision tree (entropy / information gain)
**Maths.**

$$H = -\sum_k p_k \log_2 p_k, \qquad IG = H(\text{parent}) - \sum_j \frac{n_j}{n} H(\text{child}_j)$$

Each split picks the feature and threshold with the highest information gain.

**Tuning.**

| max_depth | train AUC | validation AUC |
|---|---|---|
| 2 | 0.701 | 0.705 |
| 8 (chosen) | 0.753 | **0.730** |
| 15 | 0.816 | 0.699 |

* Shallow trees **underfit** (high bias).
* Deep trees **overfit**: train goes up while validation goes down (high variance). This is the bias-variance trade-off.

The root split is EXT_SOURCE_MEAN, the largest information gain.

### 4.4 Random forest (bagging)
**Concept.**
* 200 entropy trees.
* Each tree is trained on a **bootstrap sample** of 50% of the training rows.
* At each split it considers only **√p** randomly chosen features, which de-correlates the trees.
* The forest **averages** the trees' probabilities. Averaging many noisy, de-correlated models cuts variance.

**Our result.**
* Validation AUC by depth: 8 → 0.7497, 12 → 0.7538, **16 → 0.7555**, 20 → 0.7551.
* At depth 16 a **single** tree reaches 0.698 on validation, while the forest reaches 0.756. That gap is what bagging buys.

**Importance.** Mean entropy decrease. EXT_SOURCE_MEAN leads with about 25% of the total gain.

### 4.5 5-fold stratified cross-validation (training split)

| Model | mean ± std AUC |
|---|---|
| Logistic – vanilla | 0.7489 ± 0.0015 |
| Random forest | 0.7488 ± 0.0014 |
| Logistic – L2 | 0.7486 ± 0.0015 |
| Logistic – L1 | 0.7479 ± 0.0015 |
| OLS (diagnostic) | 0.7478 ± 0.0017 |
| Decision tree | 0.7192 ± 0.0026 |

* The small standard deviations mean the estimates are stable.
* The top four models are tied within one standard deviation.

---

## 5. Phase 5 — Evaluation and explainability (`notebooks/05_evaluation_explainability.ipynb`, `src/evaluation.py`)

### 5.1 Metrics (from the confusion matrix)

| | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | TN | FP |
| actual 1 | FN | TP |

* **Precision** = TP / (TP + FP): of the people we flag, how many really default.
* **Recall** = TP / (TP + FN): of all defaulters, how many we catch.
* **F1** = 2·P·R / (P + R): the harmonic mean, which is high only if both are high.
* **ROC curve**: the true-positive rate against the false-positive rate at every threshold.
* **AUC**: the probability that a random defaulter gets a higher score than a random non-defaulter. 0.5 is random guessing and 1.0 is perfect.

### 5.2 Leaderboard (held-out test split, 46,127 applicants)

| Model | CV AUC | Test AUC | Tuned thr. | P / R / F1 @tuned |
|---|---|---|---|---|
| Logistic – vanilla | 0.7489 ± 0.0015 | 0.7535 | 0.665 | 0.237 / 0.415 / 0.302 |
| **Random forest** | 0.7488 ± 0.0014 | **0.7553** | 0.624 | 0.244 / 0.397 / 0.303 |
| Logistic – L2 | 0.7486 ± 0.0015 | 0.7526 | 0.656 | 0.232 / 0.423 / 0.300 |
| Logistic – L1 | 0.7479 ± 0.0015 | 0.7518 | 0.646 | 0.227 / 0.437 / 0.298 |
| OLS (diagnostic) | 0.7478 ± 0.0017 | 0.7520 | 0.150 | 0.225 / 0.459 / 0.302 |
| Decision tree | 0.7192 ± 0.0026 | 0.7274 | 0.625 | 0.197 / 0.488 / 0.281 |

* **Winner: random forest.** It was chosen by *validation* AUC (0.7555), and the test split confirms it.
* The lead over logistic regression is tiny, so logistic regression remains the more explainable choice.

**Threshold tuning.**
* At the default threshold of 0.50, the weighted models catch 65–69% of defaulters, but only 16–17% of the people they flag really default.
* We pick the threshold that **maximises F1 on validation**, about 0.62–0.67.
* At that threshold, about 1 in 4 flagged applicants really defaults. That is roughly 3× the 8% base rate.

**Random forest at threshold 0.624 (test split):** TP 1,478, FN 2,246, FP 4,569, TN 37,834.

### 5.3 Calibration: why log-loss looks bad, and the fix
* Class weighting multiplies the fitted odds by about w₁/w₀. The mean score becomes about 0.42 instead of 0.08.
* So the weighted models' log-loss (0.59) is *worse* than a constant 8.07% guess (0.2806).
* **Fix:** odds_corrected = odds × w₀/w₁, then convert back to a probability.
  * Logistic log-loss falls from 0.5900 to **0.2476**, and Brier from 0.2018 to **0.0681**.
  * The mean corrected probability is 0.081, which matches the real rate.
* **AUC is unchanged**, because the correction preserves the order of the scores.

### 5.4 Odds ratios (explaining logistic regression)
**Maths.** OR = e^β: the factor by which the odds of default change for a one-unit increase in a feature. Numeric features are standardized, so for them one unit means one standard deviation. OR < 1 is protective and OR > 1 raises risk.

Correlated features move together, so we report **realistic scenarios** that change related columns together. We use L2 as a stability check.

| Scenario | OR (vanilla) | OR (L2) |
|---|---|---|
| All three external scores +0.1 | 0.556 (−44%) | 0.563 |
| Loan-to-value +0.1 | 1.166 | 1.131 |
| 5 more years employed (age fixed) | 0.925 | 0.936 |
| Both region ratings +1 | 1.186 | 1.178 |
| Region rating alone +1 (twin fixed: unrealistic) | 0.853 | 0.926 |
| Low-skill Laborers vs Accountants | 1.524 | 1.093 |
| Male vs female | 1.345 | 1.311 |

**Lesson.** Moving one region rating while its near-twin stays fixed gives a *protective* OR (0.853). That is the opposite of the realistic combined effect (1.186), and it shows why single coefficients mislead under multicollinearity. The occupation effect shrinks a lot under L2, so treat it with caution.

### 5.5 Error analysis
* **Missed defaulters (FN)** look like good clients: higher external scores (median 0.482), older (42.8 years), longer employment. Nothing in the application warns of their later difficulties.
* **Wrongly flagged clients (FP)** look like defaulters: young (34.1), low external scores (0.291), yet they repay.
* The score distributions of the two classes overlap heavily. That explains the ~0.75 AUC ceiling with the application table alone.

### 5.6 Fairness
CODE_GENDER is in the data, and the model uses it (male vs female OR ≈ 1.3). Many credit regulations forbid using it, and models can also learn it indirectly through correlated features. A real deployment would remove it and audit outcomes across groups.

### 5.7 Inference on application_test.csv
The winning pipeline scored all **48,744** unlabelled applicants. **13.7%** are flagged at the tuned threshold, similar to the 13.1% on the labelled test split, which is a sanity check that the pipeline transfers to new data. There is no TARGET, so no metric can be computed.

---

## 6. Phase 6 — Reproducibility

* `python scripts/run_pipeline.py` re-runs notebooks 01–05, then rebuilds the report, the slides and the README leaderboard. `--docs` rebuilds only the documents.
* Seed 42 is used everywhere. The split is saved by ID, and the package versions are pinned in `requirements.txt`.
* `data/` and the zip are in `.gitignore`, so the raw CSVs are never committed.

---

## 7. Likely viva questions, with short answers

**Q: Why not use accuracy?**
A: 91.93% accuracy is possible while catching zero defaulters. ROC-AUC measures ranking quality regardless of threshold and imbalance.

**Q: What is data leakage, and how did you prevent it?**
A: Leakage means using validation or test information while training. We split first, except for row-wise fixes. Every learned step is inside one Pipeline fitted on training rows and re-fitted in every CV fold. Validation chooses C, depth and threshold, and test is scored once.

**Q: Why stratify the split?**
A: So that train, validation and test all keep the 8.07% default rate. Otherwise a split could get too few defaulters to evaluate fairly.

**Q: What is the difference between validation and test?**
A: Validation is used for decisions: hyper-parameters and threshold. Test is used only to *report* performance, once. If we tuned on test, its score would be optimistic.

**Q: Why K-fold CV as well?**
A: One validation split is one random sample. 5-fold CV gives a mean ± std, showing how stable the score is (±0.0015).

**Q: Why does linear regression fail for classification?**
A: Its outputs aren't bounded (12% were below 0), its residuals are heteroscedastic, and it is very sensitive to outliers. Logistic regression models the log-odds and outputs valid probabilities.

**Q: Explain the sigmoid and log-odds.**
A: σ(z) = 1 / (1 + e^(−z)) squashes any number into (0, 1). The inverse says log(p / (1 − p)) = β₀ + βᵀx, so each coefficient changes the log-odds linearly, and e^β is the odds ratio.

**Q: L1 vs L2?**
A: L2 shrinks all coefficients smoothly and shares weight between correlated twins. L1 sets some coefficients exactly to zero (66 of 140 in our run), which is feature selection. A smaller C means a stronger penalty.

**Q: Why did you choose C = 0.001 and not the highest-AUC C?**
A: The AUC was flat from C = 0.001 to 1, so we took the strongest penalty, and therefore the simplest model, within 0.001 AUC of the best.

**Q: What is entropy and information gain?**
A: Entropy measures impurity: 0 for a pure node and 1 bit for a 50/50 node. Information gain is the drop in weighted entropy after a split, and the tree chooses the split with the largest gain.

**Q: Why is the random forest better than one tree?**
A: Bootstrap samples plus random feature subsets make the trees different. Averaging them reduces variance. At depth 16, one tree scores 0.698 and the forest 0.756.

**Q: What does class_weight='balanced' do?**
A: It multiplies each defaulter's loss by 6.19 and each non-defaulter's by 0.54, so both classes matter equally in total. No rows are created or removed.

**Q: Why is the tuned threshold 0.62 and not 0.5?**
A: Class weights inflate the scores, so 0.5 flags too many people. We pick the threshold with the best F1 on validation.

**Q: Your log-loss is worse than guessing 8%. Is the model bad?**
A: No. The weighting inflates the probabilities, but the ranking (AUC) is good. After dividing the odds by w₁/w₀, the log-loss drops to 0.248, better than the constant 0.281, with AUC unchanged.

**Q: Why frequency encoding for ORGANIZATION_TYPE?**
A: It has 58 levels. OHE would add 57 sparse columns, while frequency encoding adds one. It doesn't use TARGET, so it cannot leak.

**Q: Why drop="first" in OHE?**
A: With all dummies present they sum to 1, which is perfectly collinear with the intercept (the dummy-variable trap). The dropped category becomes the reference for odds ratios.

**Q: Why Winsorize and log-transform income?**
A: The maximum income is 117 million, and a single applicant changed the OLS slope about 27-fold. Clipping to the training p1/p99 and then log1p limits that influence without deleting real people. Trees don't need it.

**Q: Is missingness MCAR?**
A: We can't prove MCAR, and we can't separate MAR from MNAR without the missing values. For 55 columns, missingness is clearly linked to other data or to default, so they are *not* MCAR. Some are structural, such as no car meaning no car age.

**Q: Why not XGBoost, SVM or neural networks?**
A: They are outside the course scope. The brief limits us to taught methods: regression, logistic regression, trees, bagging and random forests.

**Q: Which features matter most?**
A: The external scores, by far, followed by loan-to-value, payment rate, age and employment length. Two of these are engineered features.

**Q: What are the limitations?**
A:
* We used only the application table.
* We ran no formal hypothesis tests.
* F1 treats both error types as equally costly.
* The calibration correction is exact only for logistic regression.
* Gender is used by the model, which is a fairness concern.

**Q: Where does a given number in the report come from?**
A: From `reports/results/`, written by the notebooks. The report and slides scripts read those files, so the documents can't drift from the code.
