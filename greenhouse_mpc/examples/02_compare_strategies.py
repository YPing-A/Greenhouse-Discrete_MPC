"""
Example 2: Compare All MPC Strategies
======================================

Runs Continuous MPC, On-Off MPC, and PS-MPC on the same data
and compares their temperature tracking and control actions.

Usage:
    python 02_compare_strategies.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from greenhouse_mpc.models import GreenhouseModel
from greenhouse_mpc.controllers import ContinuousMPC, OnOffMPC, PSMPC
from greenhouse_mpc.utils import plot_growth_with_mpc
from greenhouse_mpc.utils.target_schedule import target_schedule


def main():
    print("=" * 60)
    print("Example 2: Compare All MPC Strategies")
    print("=" * 60)

    # Use a subset of data for faster comparison
    env = GreenhouseModel()
    env.df = env.df.iloc[:600].reset_index(drop=True)
    env.time = env.df["time"].values.astype(float)
    env.disturb = env.df[["T_out", "RH_out", "RH_in", "I_Glob"]].values.astype(float)

    print(f"Using {len(env.df)} data points (~{len(env.df)*300/3600:.1f} hours)")

    strategies = {
        "Continuous MPC": ContinuousMPC(target_fn=target_schedule),
        "On-Off MPC": OnOffMPC(target_fn=target_schedule),
        "PS-MPC": PSMPC(target_fn=target_schedule),
    }

    results = {}
    for name, controller in strategies.items():
        print(f"\nRunning {name}...")
        results[name] = controller.run(env)

    # Compare
    plot_growth_with_mpc(results, env)

    print("\nDone. All strategies plotted.")


if __name__ == "__main__":
    main()
