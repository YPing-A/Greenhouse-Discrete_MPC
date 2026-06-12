"""
PWM Signal Generation for Greenhouse Actuators
================================================

Converts continuous control actions [0, 1] / [0, 2] into
Pulse-Width Modulation (PWM) signals suitable for discrete
actuator switching.

For the fan (u1 ∈ [0, 2]), the signal is scaled by 0.5 to
give a duty cycle in [0, 1] before PWM encoding.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def pwm_encode(
    u: np.ndarray,
    pwm_freq: float = 5.0,
    duration: float = 1.0,
    fs: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert continuous control actions to PWM signals.

    Parameters
    ----------
    u : np.ndarray, shape (N, 5) or (5,)
        Continuous control actions.
    pwm_freq : float
        PWM carrier frequency (Hz).
    duration : float
        Duration of the PWM signal (seconds).
    fs : float
        Sampling frequency (Hz).

    Returns
    -------
    duty : np.ndarray
        Duty cycles corresponding to u (u1/2 for fan channel).
    pwm : np.ndarray, shape (S, 5)
        Binary PWM signal per channel (0 or 1; fan channel ×2).
    t_full : np.ndarray
        Time vector for the PWM signal.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u.reshape(1, -1)

    n_rows, n_cols = u.shape

    # Fan channel (u1) is in [0,2], scale to [0,1]
    u_scaled = u.copy()
    u_scaled[:, 0] = u_scaled[:, 0] / 2.0

    duty = u_scaled

    n_samples = int(np.ceil(duration * fs))
    t = np.arange(n_samples) / fs
    period = 1.0 / pwm_freq

    pwm = np.zeros((n_samples * n_rows, n_cols), dtype=int)

    for i in range(n_rows):
        for j in range(n_cols):
            time_in_period = np.mod(t, period)
            pwm[i * n_samples : (i + 1) * n_samples, j] = (
                time_in_period < duty[i, j] * period
            ).astype(int)

    t_full = np.tile(t, n_rows)

    # Restore fan channel scale for the output
    pwm[:, 0] = pwm[:, 0] * 2

    return duty, pwm, t_full


class PWMController:
    """Converts continuous MPC actions to PWM and runs simulation.

    Parameters
    ----------
    pwm_freq : float
        PWM carrier frequency (Hz).
    fs : float
        Sampling frequency for PWM signal (Hz).
    dt_action : float
        Duration each PWM pattern is held (seconds).
    """

    def __init__(self, pwm_freq: float = 5.0, fs: float = 200.0, dt_action: float = 1.0):
        self.pwm_freq = pwm_freq
        self.fs = fs
        self.dt_action = dt_action

    def encode(self, u_seq: np.ndarray) -> np.ndarray:
        """Encode a sequence of actions into a single PWM signal.

        Parameters
        ----------
        u_seq : np.ndarray, shape (N, 5)
            Sequence of continuous actions.

        Returns
        -------
        pwm_signal : np.ndarray, shape (N * S, 5)
            Concatenated PWM for the full sequence.
        """
        all_pwm = []
        for u in u_seq:
            _, pwm, _ = pwm_encode(u, self.pwm_freq, self.dt_action, self.fs)
            all_pwm.append(pwm)
        return np.vstack(all_pwm)
