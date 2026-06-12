"""
Example 3: Strawberry Growth Simulation
=========================================

Demonstrates the standalone strawberry growth simulator with
temperature stress effects.

Usage:
    python 03_strawberry_growth.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from greenhouse_mpc.models import StrawberryGrowthSimulator
from greenhouse_mpc.utils.visualization import plot_strawberry_results


def main():
    print("=" * 60)
    print("Example 3: Strawberry Growth Simulation")
    print("=" * 60)

    # --- 1. Create simulator with custom params ---
    sim = StrawberryGrowthSimulator(
        {
            "sim_days": 140,
            "t_high_stress": 30.0,  # slightly lower heat stress threshold
        }
    )

    # --- 2. Generate environment data ---
    sim.generate_env_data(seed=42)

    # --- 3. Run simulation ---
    df = sim.run_simulation()

    # --- 4. Print key stats ---
    sim.print_key_stats()

    # --- 5. Plot ---
    plot_strawberry_results(
        df,
        stress_thresholds={"t_high_stress": 30.0, "t_low_stress": 5.0},
        save_path="strawberry_results.png",
    )

    # --- 6. Save to Excel ---
    sim.save_result("strawberry_simulation.xlsx")

    print("Done.")


if __name__ == "__main__":
    main()
