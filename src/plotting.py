"""Shared plotting helpers so every figure has the same style and is saved to disk."""
import matplotlib.pyplot as plt
import seaborn as sns

from src import config

# Colour used for "defaulted" (TARGET = 1) vs "repaid" (TARGET = 0) everywhere.
COLOR_REPAID = "#4C72B0"
COLOR_DEFAULT = "#C44E52"
TARGET_PALETTE = {0: COLOR_REPAID, 1: COLOR_DEFAULT}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.titleweight": "bold"})


def save_figure(fig, name: str) -> None:
    """Save into reports/figures/<name>.png (used by the report and slides)."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", bbox_inches="tight")
