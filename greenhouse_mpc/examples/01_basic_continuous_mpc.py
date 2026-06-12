"""
Example 1: Basic Continuous MPC
================================

Demonstrates the simplest usage: run the continuous MPC controller
with synthetic weather data and plot results.

Usage:
    python 01_basic_continuous_mpc.py
"""

import os
import sys

# Add parent to path if running from examples/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from greenhouse_mpc.models import GreenhouseModel
from greenhouse_mpc.controllers import ContinuousMPC
from greenhouse_mpc.utils import plot_mpc_results
from greenhouse_mpc.utils.target_schedule import target_schedule


def main():
    print("=" * 60)
    print("Example 1: Basic Continuous MPC")
    print("=" * 60)

    # --- 1. Create greenhouse model (synthetic data) ---
    env = GreenhouseModel()
    print(f"Loaded {len(env.df)} weather data points")
    print(f"Temperature range: {env.disturb[:, 0].min():.1f} – {env.disturb[:, 0].max():.1f} °C")

    # --- 2. Create MPC controller ---
    mpc = ContinuousMPC(target_fn=target_schedule)

    # --- 3. Run MPC ---
    result = mpc.run(env)

    # --- 4. Print summary ---
    print(f"\nMPC completed: {len(result['time_ctrl'])} control steps")
    print(f"Total cost: {result.get('cost_total', 'N/A'):.2f}")
    print(f"Final temperature: {result['x_traj'][-1]:.2f} °C")

    # --- 5. Plot ---
    plot_mpc_results(env, result)

    print("Done.")


if __name__ == "__main__":
    main()
