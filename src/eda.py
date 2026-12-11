"""Phase 2 - exploratory data analysis helpers.

All EDA is run on the TRAINING split only, so nothing we "learn by looking"
comes from the validation or test rows used later for honest evaluation.
"""
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src import config
from src.plotting import COLOR_DEFAULT


def default_rate_table(frame: pd.DataFrame, column: str, min_count: int = 0) -> pd.DataFrame:
    """Default rate (share of TARGET = 1) and sample size for every category."""
    groups = frame[column]
    if not pd.api.types.is_numeric_dtype(groups):
        groups = groups.fillna("Missing")       # missing is shown as its own group
    table = (frame.groupby(groups, observed=True)[config.TARGET]
             .agg(applicants="count", defaults="sum", default_rate="mean"))
    table.index = table.index.astype(str)
    table["default_rate_pct"] = table["default_rate"] * 100
    table = table[table["applicants"] >= min_count]
    return table.sort_values("default_rate_pct", ascending=False)


MIN_RELIABLE_COUNT = 500   # groups smaller than this give unstable default rates


def plot_default_rate(ax, table: pd.DataFrame, title: str, overall_rate_pct: float) -> None:
    """Horizontal bar chart of default rate, annotated with the sample count n.
    Bars of small groups (n < 500) are drawn in light grey: their rates are unreliable."""
    ordered = table.sort_values("default_rate_pct")
    colors = np.where(ordered["applicants"] >= MIN_RELIABLE_COUNT, "#8172B2", "#C8C8C8")
    bars = ax.barh(ordered.index, ordered["default_rate_pct"], color=colors)
    overall_line = ax.axvline(overall_rate_pct, color=COLOR_DEFAULT, ls="--", lw=1.2,
                              label=f"overall {overall_rate_pct:.1f}%")
    legend_handles = [overall_line]
    if (ordered["applicants"] < MIN_RELIABLE_COUNT).any():
        legend_handles.append(Patch(color="#C8C8C8", label=f"n < {MIN_RELIABLE_COUNT} (unreliable)"))
    for bar, count in zip(bars, ordered["applicants"]):
        ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                f"n={count:,}", va="center", fontsize=7)
    ax.set_title(title)
    ax.set_xlabel("Default rate (% with TARGET = 1)")
    ax.set_ylabel("")
    ax.set_xlim(0, ordered["default_rate_pct"].max() * 1.3)
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8)


def binned_default_rate(frame: pd.DataFrame, column: str, bins: int = 10) -> pd.DataFrame:
    """Split a continuous column into quantile bins (equal-sized groups) and
    compute the default rate in each bin -> shows the SHAPE of the relationship."""
    values = frame[[column, config.TARGET]].dropna()
    values["bin"] = pd.qcut(values[column], q=bins, duplicates="drop")
    table = values.groupby("bin", observed=True).agg(
        bin_middle=(column, "median"), applicants=(config.TARGET, "count"),
        default_rate=(config.TARGET, "mean"))
    table["default_rate_pct"] = table["default_rate"] * 100
    return table.reset_index(drop=True)


def target_correlations(frame: pd.DataFrame, columns) -> pd.Series:
    """Pearson correlation of each numeric column with the 0/1 TARGET.

    (Pearson correlation with a binary variable is called the point-biserial
    correlation.) It only measures LINEAR association and ignores missing rows.
    """
    return frame[columns].corrwith(frame[config.TARGET]).dropna().sort_values()


def highly_correlated_pairs(frame: pd.DataFrame, columns, threshold: float = 0.8) -> pd.DataFrame:
    """Feature pairs whose absolute correlation exceeds `threshold` (multicollinearity)."""
    corr = frame[columns].corr()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("correlation").reset_index()
    pairs.columns = ["feature_1", "feature_2", "correlation"]
    pairs = pairs[pairs["correlation"].abs() > threshold]
    return pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)
