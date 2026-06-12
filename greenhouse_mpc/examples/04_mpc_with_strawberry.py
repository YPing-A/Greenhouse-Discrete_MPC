"""
Example 4: Coupled MPC + Strawberry Growth
============================================

Runs an MPC controller and then evaluates the strawberry yield
under the resulting temperature regime.

Usage:
    python 04_mpc_with_strawberry.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from greenhouse_mpc.models import GreenhouseModel, StrawberryGrowthSimulator
from greenhouse_mpc.controllers import ContinuousMPC, OnOffMPC
from greenhouse_mpc.utils import plot_mpc_results
from greenhouse_mpc.utils.target_schedule import target_schedule
from greenhouse_mpc.utils.growth_integration import GrowthIntegrationRunner, IntegrationConfig


def main():
    print("=" * 60)
    print("Example 4: MPC + Strawberry Growth Integration")
    print("=" * 60)

    # --- 1. Create models ---
    env = GreenhouseModel()
    strawberry = StrawberryGrowthSimulator({"sim_days": 140})

    # --- 2. Create integration runner ---
    runner = GrowthIntegrationRunner(env, strawberry)

    # --- 3. Run Continuous MPC ---
    print("\n--- Running Continuous MPC ---")
    result = runner.run_continuous_mpc(target_fn=target_schedule)
    print(f"MPC completed. Final T_in: {result['x_traj'][-1]:.1f} °C")

    # --- 4. Run strawberry ---
    print("\n--- Running Strawberry Growth ---")
    strawberry_df = runner.run_strawberry()
    strawberry.print_key_stats()

    # --- 5. Compare with On-Off MPC ---
    print("\n--- Running On-Off MPC for comparison ---")
    # Re-initialize a separate strawberry for On-Off
    strawberry2 = StrawberryGrowthSimulator({"sim_days": 140})
    runner2 = GrowthIntegrationRunner(env, strawberry2)
    result2 = runner2.run_onoff_mpc(target_fn=target_schedule)
    strawberry_df2 = runner2.run_strawberry()

    # --- 6. Compare yields ---
    print("\n--- Yield Comparison ---")
    print(f"Continuous MPC: final yield = {strawberry_df['yield_kg_m2'].iloc[-1]:.3f} kg/m²")
    print(f"On-Off MPC:      final yield = {strawberry_df2['yield_kg_m2'].iloc[-1]:.3f} kg/m²")

    # --- 7. Plot MPC results ---
    plot_mpc_results(env, result, save_path="continuous_mpc_results.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
