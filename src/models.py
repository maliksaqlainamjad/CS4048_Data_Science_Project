"""Phase 4 - model definitions, tuning helpers and cross-validation.

All classifiers use class_weight="balanced" (Phase 3) and the same random seed.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.preprocessing import build_preprocessor

# ------------------------------------------------------------------ settings
L2_C_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0]
L1_C_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1]
TREE_DEPTH_GRID = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]
FOREST_DEPTH_GRID = [8, 12, 16, 20]
FOREST_TREES = 200
TREE_MIN_LEAF = 100          # every leaf must contain >= 100 training applicants
FOREST_MIN_LEAF = 50
CV_FOLDS = 5


# ------------------------------------------------------------------ model builders
def ols_model():
    """Ordinary Least Squares: minimises the sum of squared errors (the diagnostic model)."""
    return LinearRegression()


def vanilla_logistic():
    """Logistic regression with NO penalty (C = infinity) -> pure maximum likelihood.
    (scikit-learn 1.9 expresses 'no penalty' as C=np.inf.)"""
    return LogisticRegression(C=np.inf, class_weight="balanced", max_iter=3000,
                              random_state=config.RANDOM_STATE)


def l2_logistic(C: float):
    """Ridge-style logistic regression: loss + (1 / C) * sum(beta^2) / 2.
    Smaller C = stronger penalty = coefficients shrunk towards 0."""
    return LogisticRegression(C=C, l1_ratio=0.0, class_weight="balanced", max_iter=3000,
                              random_state=config.RANDOM_STATE)


def l1_logistic(C: float):
    """Lasso-style logistic regression: loss + (1 / C) * sum(|beta|).
    The absolute-value penalty can push coefficients to EXACTLY 0 (feature selection)."""
    return LogisticRegression(C=C, l1_ratio=1.0, solver="liblinear", class_weight="balanced",
                              max_iter=3000, random_state=config.RANDOM_STATE)


def decision_tree(max_depth: int):
    """Tree that chooses each split by maximum information gain (entropy reduction)."""
    return DecisionTreeClassifier(criterion="entropy", max_depth=max_depth,
                                  min_samples_leaf=TREE_MIN_LEAF, class_weight="balanced",
                                  random_state=config.RANDOM_STATE)


def random_forest(max_depth: int):
    """Bagging ensemble of entropy trees.

    * each tree is trained on a bootstrap sample (rows drawn with replacement; here
      50 % of the training size to keep training time reasonable)
    * at every split only sqrt(n_features) randomly chosen features are considered
    * the forest's probability is the average of the trees' probabilities
    """
    return RandomForestClassifier(n_estimators=FOREST_TREES, criterion="entropy",
                                  max_depth=max_depth, min_samples_leaf=FOREST_MIN_LEAF,
                                  max_features="sqrt", bootstrap=True, max_samples=0.5,
                                  class_weight="balanced", n_jobs=-1,
                                  random_state=config.RANDOM_STATE)


def full_pipeline(groups: dict, estimator) -> Pipeline:
    """Preprocessing + model in ONE object -> fitting it never touches held-out rows."""
    return Pipeline([("preprocess", build_preprocessor(groups)), ("model", estimator)])


# ------------------------------------------------------------------ helpers
def scores(model, X) -> np.ndarray:
    """Predicted probability of class 1 (for OLS: the raw prediction, which is NOT a probability)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def tune_on_validation(builder, grid, X_train, y_train, X_val, y_val, describe=None) -> pd.DataFrame:
    """Fit one model per hyper-parameter value on TRAIN, score ROC-AUC on VALIDATION.
    The test split is never involved in this choice."""
    rows = []
    for value in grid:
        model = builder(value).fit(X_train, y_train)
        row = {"param": value,
               "train_auc": roc_auc_score(y_train, scores(model, X_train)),
               "validation_auc": roc_auc_score(y_val, scores(model, X_val))}
        if describe is not None:
            row.update(describe(model))
        rows.append(row)
    return pd.DataFrame(rows)


def cross_validate_auc(pipeline, X, y, n_jobs=1) -> np.ndarray:
    """5-fold STRATIFIED cross-validation on the training split.

    The full pipeline (imputers, Winsorizer, encoders, scaler, model) is re-fitted on
    4 folds and scored on the 5th, five times -> mean +/- std of ROC-AUC.
    """
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    final_step = pipeline.steps[-1][1]
    # A regressor (OLS) has no predict_proba: rank applicants by its raw prediction instead.
    scoring = ("roc_auc" if hasattr(final_step, "predict_proba")
               else make_scorer(roc_auc_score, response_method="predict"))
    return cross_val_score(pipeline, X, y, cv=folds, scoring=scoring, n_jobs=n_jobs)
