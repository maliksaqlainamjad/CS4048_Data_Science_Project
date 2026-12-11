"""Phase 5 - evaluation metrics, threshold tuning and the leaderboard."""
import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

EPSILON = 1e-6


def as_probability(scores: np.ndarray) -> np.ndarray:
    """Clip scores into (0, 1). Only changes OLS output, which can leave that range;
    the logistic and tree models already return valid probabilities."""
    return np.clip(scores, EPSILON, 1 - EPSILON)


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    """Class-1 precision / recall / F1 when 'default' is predicted for score >= threshold.

    precision = TP / (TP + FP)  - of the applicants we flag, how many really default?
    recall    = TP / (TP + FN)  - of the real defaulters, how many do we catch?
    F1        = 2 * precision * recall / (precision + recall)  (harmonic mean)
    """
    predicted = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "accuracy": (tp + tn) / len(predicted),
        "flagged_pct": predicted.mean() * 100,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def best_f1_threshold(y_true, scores) -> float:
    """Threshold that maximises F1 - computed on the VALIDATION split only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall + 1e-12), 0)
    # precision/recall have one more element than thresholds; drop the last point
    return float(thresholds[np.argmax(f1[:-1])])


def probability_metrics(y_true, scores) -> dict:
    """Log-Loss (cross-entropy) and Brier score (mean squared error of probabilities).
    Lower is better for both; they reward probabilities that match real frequencies."""
    p = as_probability(scores)
    return {"log_loss": log_loss(y_true, p, labels=[0, 1]), "brier": brier_score_loss(y_true, p)}


def build_leaderboard(validation: pd.DataFrame, test: pd.DataFrame, model_names, cv_results: pd.DataFrame,
                      configuration: dict, target: str = "TARGET") -> tuple:
    """One row per model with all metrics required by the assignment.

    * thresholds are tuned on validation predictions
    * every reported precision/recall/F1/log-loss/Brier value is measured on the TEST split
    """
    rows, thresholds = [], {}
    for name in model_names:
        tuned = best_f1_threshold(validation[target], validation[name])
        thresholds[name] = tuned
        at_default = threshold_metrics(test[target], test[name], 0.5)
        at_tuned = threshold_metrics(test[target], test[name], tuned)
        probabilistic = probability_metrics(test[target], test[name])
        rows.append({
            "Model": name,
            "Configuration": configuration.get(name, ""),
            "CV ROC-AUC (mean)": cv_results.loc[name, "cv_auc_mean"],
            "CV ROC-AUC (std)": cv_results.loc[name, "cv_auc_std"],
            "Validation ROC-AUC": roc_auc_score(validation[target], validation[name]),
            "Test ROC-AUC": roc_auc_score(test[target], test[name]),
            "Precision @0.50": at_default["precision"], "Recall @0.50": at_default["recall"],
            "F1 @0.50": at_default["f1"],
            "Tuned threshold": tuned,
            "Precision @tuned": at_tuned["precision"], "Recall @tuned": at_tuned["recall"],
            "F1 @tuned": at_tuned["f1"],
            "Log-Loss": probabilistic["log_loss"], "Brier Score": probabilistic["brier"],
        })
    return pd.DataFrame(rows), thresholds


def leaderboard_markdown(board: pd.DataFrame) -> str:
    """Compact Markdown version used in the README and report."""
    lines = ["| Model | CV ROC-AUC (mean ± std) | Test ROC-AUC | P / R / F1 @0.50 | Tuned thr. | "
             "P / R / F1 @tuned | Log-Loss | Brier |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in board.iterrows():
        lines.append(
            f"| {r['Model']} | {r['CV ROC-AUC (mean)']:.4f} ± {r['CV ROC-AUC (std)']:.4f} | {r['Test ROC-AUC']:.4f} | "
            f"{r['Precision @0.50']:.3f} / {r['Recall @0.50']:.3f} / {r['F1 @0.50']:.3f} | {r['Tuned threshold']:.3f} | "
            f"{r['Precision @tuned']:.3f} / {r['Recall @tuned']:.3f} / {r['F1 @tuned']:.3f} | "
            f"{r['Log-Loss']:.4f} | {r['Brier Score']:.4f} |")
    return "\n".join(lines)
