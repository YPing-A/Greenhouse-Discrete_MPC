"""
Example 5: PWM Signal Generation
==================================

Demonstrates how to convert continuous MPC actions to PWM signals.

Usage:
    python 05_pwm_signal.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from greenhouse_mpc.controllers.pwm import pwm_encode, PWMController


def main():
    print("=" * 60)
    print("Example 5: PWM Signal Generation")
    print("=" * 60)

    # Create a sample action sequence
    u_seq = np.array(
        [
            [1.0, 0.5, 0.3, 0.7, 0.0],
            [0.0, 0.0, 1.0, 1.0, 1.0],
            [2.0, 1.0, 0.0, 0.0, 0.5],
        ]
    )

    # Encode single action
    duty, pwm, t = pwm_encode(u_seq[0], pwm_freq=5.0, duration=1.0, fs=200)

    print(f"Duty cycle shape: {duty.shape}")
    print(f"PWM signal shape: {pwm.shape}")
    print(f"Time vector shape: {t.shape}")

    # Plot the PWM signal
    labels = ["Fan (u1)", "Pad (u2)", "Screen_in (u3)", "Screen_out (u4)", "Roof (u5)"]
    fig, axes = plt.subplots(5, 1, figsize=(10, 6), sharex=True)

    for i in range(5):
        axes[i].step(t, pwm[:, i], where="post", linewidth=0.5)
        axes[i].set_ylabel(labels[i], fontsize=9)
        axes[i].set_ylim(-0.1, 2.1)
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("PWM Signal for Greenhouse Actuators", fontsize=12)
    plt.tight_layout()
    plt.savefig("pwm_example.png", dpi=150)
    plt.show()

    # Encode full sequence
    pwm_ctrl = PWMController(pwm_freq=5.0, fs=200, dt_action=1.0)
    full_pwm = pwm_ctrl.encode(u_seq)
    print(f"\nFull sequence PWM shape: {full_pwm.shape}")

    print("\nDone.")


if __name__ == "__main__":
    main()
