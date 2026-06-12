"""
Visualization utilities for MPC and strawberry growth results.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from greenhouse_mpc.models.greenhouse_model import GreenhouseModel


# ---------------------------------------------------------------------------
# MPC result plots
# ---------------------------------------------------------------------------


def plot_mpc_results(
    env: GreenhouseModel,
    result: Dict,
    start_time: Optional[datetime] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot MPC control results: temperature tracking + control actions.

    Parameters
    ----------
    env : GreenhouseModel
        The greenhouse model (provides disturbance data).
    result : dict
        MPC result dictionary from any controller's ``run()`` method.
    start_time : datetime, optional
        Reference start time for x-axis labels.
    save_path : str, optional
        Path to save the figure.
    """
    if start_time is None:
        start_time = datetime(2023, 9, 10)

    ctrl_times = [start_time + timedelta(seconds=float(t)) for t in result["time_ctrl"]]
    full_times = [start_time + timedelta(seconds=float(t)) for t in env.time]

    _set_rcparams()

    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)

    # --- Top: Temperature tracking ---
    ax = axes[0]
    ax.plot(full_times, env.disturb[:, 0], "k-", linewidth=0.5, alpha=0.4, label="T_out")
    ax.plot(ctrl_times, result["x_traj"][:-1], "b-", linewidth=1.5, label="T_in (MPC)")
    ax.plot(ctrl_times, result["target_low"], "g--", linewidth=0.8, label="T_low (target)")
    ax.plot(ctrl_times, result["target_high"], "r--", linewidth=0.8, label="T_high (target)")
    if "hard_low" in result:
        ax.plot(ctrl_times, result["hard_low"], "gray", linewidth=0.6, linestyle=":", label="Hard low")
    if "hard_high" in result:
        ax.plot(ctrl_times, result["hard_high"], "gray", linewidth=0.6, linestyle=":", label="Hard high")
    if "cap_high" in result:
        ax.plot(ctrl_times, result["cap_high"], "m--", linewidth=0.6, label="Cap high")

    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Greenhouse Temperature Control — MPC Results")
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Bottom: Control actions ---
    ax = axes[1]
    u_traj = result["u_traj"]
    labels = ["Fan (u1)", "Pad (u2)", "Screen_in (u3)", "Screen_out (u4)", "Roof (u5)"]
    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6"]
    for i in range(5):
        ax.step(ctrl_times, u_traj[:, i], where="post", linewidth=0.8, color=colors[i], label=labels[i])
    ax.set_ylabel("Control level")
    ax.set_xlabel("Time")
    ax.legend(loc="upper right", ncol=5, fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 2.1)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axes[-1].xaxis.set_minor_locator(mdates.HourLocator(interval=6))

    fig.autofmt_xdate()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    # --- Cost breakdown (if available) ---
    if "parts" in result and isinstance(result["parts"], pd.DataFrame) and not result["parts"].empty:
        plot_cost_breakdown(result, ctrl_times, save_path)


def plot_cost_breakdown(
    result: Dict,
    ctrl_times: Optional[list] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot per-step cost breakdown from MPC results."""
    parts_df = result["parts"]
    if ctrl_times is None:
        ctrl_times = [datetime(2023, 9, 10) + timedelta(seconds=float(t)) for t in result.get("time_ctrl", [])]

    _set_rcparams()

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    cost_labels = {
        "track": "Tracking",
        "soft_box": "Constraint (soft)",
        "hard_cap": "Cap (hard)",
        "energy": "Energy",
        "light": "Light (gain)",
        "slew": "Slew rate",
    }

    for col, label in cost_labels.items():
        if col in parts_df.columns:
            ax.plot(ctrl_times, parts_df[col], label=label, linewidth=0.8)

    ax.set_ylabel("Cost components")
    ax.set_title("MPC Cost Breakdown (per step)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.autofmt_xdate()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path.replace(".png", "_cost.png"), dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Strawberry growth plots
# ---------------------------------------------------------------------------


def plot_strawberry_results(
    df: pd.DataFrame,
    stress_thresholds: Optional[dict] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot strawberry growth simulation results.

    Parameters
    ----------
    df : pd.DataFrame
        Simulation results (from StrawberryGrowthSimulator.sim_result).
    stress_thresholds : dict, optional
        With keys 't_high_stress' and 't_low_stress'.
    save_path : str, optional
        Path to save the figure.
    """
    _set_rcparams()
    thresh = stress_thresholds or {"t_high_stress": 32.0, "t_low_stress": 5.0}
    days = df["day"]

    # Identify stress days
    stress_mask = (df["t_max"] > thresh["t_high_stress"]) | (df["t_min"] < thresh["t_low_stress"])

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # --- Yield ---
    ax = axes[0]
    ax.plot(days, df["yield_kg_m2"], color="#E74C3C", linewidth=2.0, label="Yield (kg/m²)")
    _shade_stress(ax, days, stress_mask)
    ax.set_ylabel("Yield (kg FW/m²)")
    ax.set_title("Strawberry Yield (with temperature stress shading)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # --- Dry matter & LUE ---
    ax = axes[1]
    ax_twin = ax.twinx()
    ax.plot(days, df["dm_cumulative"], color="#27AE60", linewidth=2.0, label="Cumulative DM (g/m²)")
    ax_twin.plot(days, df["lue_actual"], color="#F39C12", linewidth=1.5, linestyle="-.", label="Actual LUE (g/MJ)")
    _shade_stress(ax, days, stress_mask)
    ax.set_xlabel("Days after transplanting")
    ax.set_ylabel("Dry matter (g/m²)")
    ax_twin.set_ylabel("Actual LUE (g/MJ)")
    ax.grid(True, alpha=0.3)
    lines = ax.get_lines() + ax_twin.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_growth_with_mpc(
    mpc_result_list: Dict[str, Dict],
    env: GreenhouseModel,
    strawberry_df: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None,
) -> None:
    """Compare multiple MPC strategies with temperature tracking overlay.

    Parameters
    ----------
    mpc_result_list : dict of str -> dict
        Label-to-result mapping, e.g. {"Continuous MPC": result1, "OnOff": result2}.
    env : GreenhouseModel
        The greenhouse model.
    strawberry_df : pd.DataFrame, optional
        Strawberry simulation results for a second panel.
    save_path : str, optional
        Save path for the figure.
    """
    _set_rcparams()
    start_time = datetime(2023, 9, 10)

    n_panels = 2 if strawberry_df is not None else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(15, 6 * n_panels), sharex=False)

    if n_panels == 1:
        axes = [axes]

    # Panel 1: temperature
    ax = axes[0]
    colors = plt.cm.Set1(np.linspace(0, 1, len(mpc_result_list)))
    for (label, result), color in zip(mpc_result_list.items(), colors):
        ctrl_times = [start_time + timedelta(seconds=float(t)) for t in result.get("time_ctrl", result.get("time", []))]
        traj = result["x_traj"][:-1] if len(result["x_traj"]) == len(ctrl_times) + 1 else result["x_traj"]
        ax.plot(ctrl_times, traj[: len(ctrl_times)], color=color, linewidth=1.0, label=label, alpha=0.8)

    ax.set_ylabel("Temperature (°C)")
    ax.set_title("MPC Strategy Comparison")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 2: strawberry (optional)
    if strawberry_df is not None:
        ax2 = axes[1]
        ax2.plot(strawberry_df["day"], strawberry_df["yield_kg_m2"], linewidth=2.0, color="#27AE60")
        ax2.set_xlabel("Days after transplanting")
        ax2.set_ylabel("Yield (kg/m²)")
        ax2.set_title("Strawberry Yield under Controlled Conditions")
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _set_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.unicode_minus": False,
    })


def _shade_stress(ax, days, stress_mask) -> None:
    """Shade stress days on a plot."""
    stress_days = days[stress_mask]
    if len(stress_days) > 0:
        for d in stress_days:
            ax.axvspan(d - 0.5, d + 0.5, alpha=0.15, color="gray")
