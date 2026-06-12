"""
On-Off MPC — discrete-action MPC using a pre-defined control group.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from greenhouse_mpc.models.greenhouse_model import GreenhouseModel


# ---------------------------------------------------------------------------
# Pre-defined discrete action table (16 x 5)
# ---------------------------------------------------------------------------
# Each row is [u1, u2, u3, u4, u5]:
#   u1 ∈ {0, 1, 2}  — fan speed
#   u2 ∈ {0, 1}     — pad
#   u3, u4 ∈ {0, 1} — inner/outer screen
#   u5 ∈ {0, 1}     — roof vent

CONTROL_GROUP: np.ndarray = np.array(
    [
        [1, 1, 1, 1, 0],
        [1, 1, 0, 1, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0],
        [2, 1, 1, 1, 0],
        [2, 1, 0, 1, 0],
        [2, 1, 1, 0, 0],
        [2, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
    ],
    dtype=float,
)


@dataclass
class OnOffMPCConfig:
    """Configuration for the On-Off MPC.

    Parameters
    ----------
    horizon_steps : int
        Number of prediction steps evaluated at each decision.
    w_track : float
        Weight on tracking error.
    w_energy : float
        Weight on energy cost.
    w_light : float
        Weight on light transmission.
    w_constraint : float
        Weight on soft constraint violations.
    w_hard_cap : float
        Weight on hard cap violations.
    fan_kw_per_level : float
        Fan power per speed level (kW).
    pad_kw_on : float
        Pad power when on (kW).
    kwh_price : float
        Electricity price (¥/kWh).
    area_m2 : float
        Greenhouse floor area (m²).
    """

    horizon_steps: int = 2
    w_track: float = 1.0
    w_energy: float = 80.0
    w_light: float = 1.0
    w_constraint: float = 10.0
    w_hard_cap: float = 100.0
    fan_kw_per_level: float = 2.0
    pad_kw_on: float = 1.0
    kwh_price: float = 0.6534
    area_m2: float = 28.0 * 32.0


class OnOffMPC:
    """Discrete-action MPC using combinatorial search over CONTROL_GROUP.

    At each step, evaluates the cost for all control action combinations
    across the prediction horizon and selects the one with minimum cost.

    Parameters
    ----------
    config : OnOffMPCConfig
        Controller configuration.
    target_fn : callable, optional
        Function(time) -> [low, high, hard_low, hard_high, cap_high].
    """

    def __init__(
        self,
        config: Optional[OnOffMPCConfig] = None,
        target_fn: Optional[Callable[[float], List[float]]] = None,
    ):
        self.cfg = config or OnOffMPCConfig()
        self.target_fn = target_fn
        self.control_group = CONTROL_GROUP
        self.n_actions = CONTROL_GROUP.shape[0]

    def run(self, env: GreenhouseModel) -> Dict:
        """Run On-Off MPC over the full disturbance dataset."""
        step_idx = self._build_step_indices(env.time)
        n_ctrl = len(step_idx)

        x_traj = [env.x0]
        u_traj = np.zeros((n_ctrl, 5))
        targets = []
        x = env.x0

        it = tqdm(range(n_ctrl), desc="OnOff MPC rolling", unit="step")

        for j in it:
            k = step_idx[j]
            t_now = float(env.time[k])
            d_now = env.disturb[k]

            target = self._get_target(t_now)
            targets.append(target)

            u_opt, x_next = self._solve(env, t_now, x, d_now, target)
            u_traj[j] = u_opt
            x_traj.append(x_next)
            x = x_next

        return {
            "time_ctrl": [float(env.time[i]) for i in step_idx],
            "time": env.time,
            "x_traj": np.array(x_traj),
            "u_traj": u_traj,
            "target_low": np.array([t[0] for t in targets]),
            "target_high": np.array([t[1] for t in targets]),
            "hard_low": np.array([t[2] for t in targets]),
            "hard_high": np.array([t[3] for t in targets]),
            "cap_high": np.array([t[4] for t in targets]),
        }

    def _solve(
        self,
        env: GreenhouseModel,
        t0: float,
        x0: float,
        d: np.ndarray,
        target: List[float],
    ) -> tuple:
        """Evaluate all action combinations, select the best one.

        Returns (best_action, next_state).
        """
        H = self.cfg.horizon_steps
        cost_matrix = np.zeros((H, self.n_actions))
        state_matrix = np.zeros((H + 1, self.n_actions))
        state_matrix[0, :] = x0

        for h in range(H):
            for a in range(self.n_actions):
                u = self.control_group[a]
                y0 = float(state_matrix[h, a])
                x_next = env.step(y0, t0 + h * env._find_next_dt(t0), u, d)

                cost = self._action_cost(x_next, u, d, env, target)
                cost_matrix[h, a] = cost
                state_matrix[h + 1, a] = x_next

        # For each action, sum costs across the horizon
        total_costs = cost_matrix.sum(axis=0)
        best_idx = int(np.argmin(total_costs))
        return self.control_group[best_idx], float(state_matrix[1, best_idx])

    def _action_cost(self, x_next: float, u: np.ndarray, d: np.ndarray, env, target: List[float]) -> float:
        """Compute cost for a single action."""
        low, high, hard_low, hard_high, cap_high = target

        penalty = max(0, x_next - high) ** 2 + max(0, low - x_next) ** 2
        constraint = max(0, x_next - hard_high) ** 2 + max(0, hard_low - x_next) ** 2
        cap_violation = max(0, x_next - cap_high) ** 2

        # Light transmission
        u3, u4 = u[2], u[3]
        p = env.p
        tao_covPAR = (
            p["tao_GlobPAR"] * (1.0 - u3) * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * u4 * (1.0 - u3)
            + p["tao_GlobPAR"] * p["inner_screen_transmittance"] * u3 * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * p["inner_screen_transmittance"] * u3 * u4
        )
        glob_par = d[3] * tao_covPAR

        # Energy
        fan_energy = np.sum(u[0] * self.cfg.fan_kw_per_level)
        pad_energy = np.sum(u[1] * self.cfg.pad_kw_on)
        energy_cost = (fan_energy + pad_energy) * self.cfg.kwh_price * 300 / 3600.0 / self.cfg.area_m2

        return (
            self.cfg.w_track * np.sqrt(penalty)
            + self.cfg.w_energy * energy_cost
            + self.cfg.w_constraint * constraint
            + self.cfg.w_hard_cap * np.sqrt(np.sum(cap_violation))
            - self.cfg.w_light * glob_par
        )

    def _get_target(self, t_now: float) -> List[float]:
        if self.target_fn is not None:
            return self.target_fn(t_now)
        return [18, 28, 5, 30, 30]

    @staticmethod
    def _build_step_indices(times: np.ndarray) -> List[int]:
        idxs = [0]
        for k in range(1, len(times)):
            if times[k] - times[idxs[-1]] >= 300 - 1e-6:
                idxs.append(k)
        if idxs[-1] != len(times) - 1:
            idxs.append(len(times) - 1)
        return sorted(set(idxs))
