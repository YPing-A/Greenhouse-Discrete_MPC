"""
Publication-quality plotting utilities for greenhouse parameter estimation.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

JOURNAL_RC_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.unicode_minus": False,
    "font.size": 15,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "legend.fontsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "lines.linewidth": 1.2,
    "lines.markersize": 3,
    "grid.linestyle": "--",
    "grid.alpha": 0.4,
    "grid.color": "#CCCCCC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

COLORS = {
    "measured": "#2F4F4F",
    "sim_before": "#B0C4DE",
    "sim_after": "#DC143C",
    "ideal": "#808080",
}


def apply_journal_style() -> None:
    """Apply matplotlib rcParams for journal-style figures."""
    plt.rcParams.update(JOURNAL_RC_PARAMS)


def plot_temperature_validation(
    time_sec: np.ndarray,
    y_measured: np.ndarray,
    y_simulated: np.ndarray,
    mae: float,
    start_date: datetime = datetime(2025, 7, 21),
    save_path: Optional[str | Path] = "result/LongPer-combined_temperature_plots.png",
    xlim_days: float = 39.0,
) -> None:
    """
    Plot measured vs. simulated indoor temperature (time series + correlation).

    Parameters
    ----------
    time_sec : ndarray
        Elapsed time in seconds from simulation start.
    y_measured, y_simulated : ndarray
        Measured and simulated temperature trajectories (°C).
    mae : float
        Mean absolute error displayed on the figure.
    start_date : datetime
        Reference date for the x-axis day counter.
    save_path : str or Path, optional
        Output path for the time-series figure.
    xlim_days : float
        Upper limit of the x-axis in days.
    """
    apply_journal_style()

    day_numbers = time_sec.astype(float) / 86400.0

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(
        day_numbers, y_measured,
        color=COLORS["measured"], label="Measured temperature",
        linewidth=1.5, alpha=0.9, marker="o", markersize=3, markevery=10,
        markeredgecolor="white", markeredgewidth=0.3,
    )
    ax.plot(
        day_numbers, y_simulated,
        color=COLORS["sim_after"], label="Simulated temperature",
        linewidth=1.5, alpha=0.9,
    )

    ax.set_ylabel("Air Temperature (°C)")
    ax.set_xlabel("Time (days)")
    ax.set_title(
        "Comparison of Measured and Simulated Greenhouse Air Temperatures",
        pad=12, fontweight="bold",
    )

    temp_min = min(np.min(y_measured), np.min(y_simulated)) - 0.5
    temp_max = max(np.max(y_measured), np.max(y_simulated)) + 0.5
    ax.set_ylim(temp_min, temp_max)
    ax.set_xlim(0, xlim_days)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4, color="#CCCCCC")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    ax.text(
        0.02, 0.95, f"MAE = {mae:.4f} °C",
        transform=ax.transAxes, va="top", ha="left",
        bbox=dict(boxstyle="square,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#DDDDDD"),
    )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.2)

    plt.tight_layout()
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # Correlation scatter plot
    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 8))
    slope, intercept, r_value, _, _ = linregress(y_measured, y_simulated)

    ax2.scatter(
        y_measured, y_simulated,
        color=COLORS["measured"], alpha=0.6,
        edgecolors="white", linewidth=0.4, s=30, label="Data points",
    )
    temp_range = np.linspace(temp_min - 1, temp_max + 1, 50)
    ax2.plot(
        temp_range, temp_range,
        color=COLORS["ideal"], linestyle="--", alpha=0.8, linewidth=1.0,
        label="Ideal: $y = x$",
    )

    ax2.set_xlabel("Measured Temperature (°C)")
    ax2.set_ylabel("Simulated Temperature (°C)")
    ax2.set_title("Correlation Between Measured and Simulated Temperatures", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left")
    ax2.text(
        0.05, 0.95,
        f"$R^2$ = {r_value**2:.4f}\nSlope = {slope:.4f}\nIntercept = {intercept:+.4f} °C",
        transform=ax2.transAxes, va="top", ha="left",
        bbox=dict(boxstyle="square,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#DDDDDD"),
    )

    plt.tight_layout()
    corr_path = Path("result/LongPer-temperature_correlation_journal-en.png")
    corr_path.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(corr_path, dpi=600, bbox_inches="tight")
    plt.show()
    plt.close(fig2)
