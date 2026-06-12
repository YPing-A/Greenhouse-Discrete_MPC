"""
PS-MPC — Probability-based (Strategy-Selection) MPC
=====================================================

A computationally efficient MPC variant that evaluates a finite
set of candidate action strategies (from On-Off control group)
over multiple prediction horizons and selects the best one based
on cumulative cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from greenhouse_mpc.controllers.onoff_mpc import CONTROL_GROUP
from greenhouse_mpc.models.greenhouse_model import GreenhouseModel


@dataclass
class PSMPCConfig:
    """Configuration for PS-MPC.

    Parameters
    ----------
    horizons : list of float
        Prediction horizons (seconds) to evaluate. Each horizon is
        a different "time scale" considered for decision making.
    w_track : float
        Tracking error weight.
    w_energy : float
        Energy cost weight.
    w_light : float
        Light transmission weight.
    w_constraint : float
        Constraint violation weight.
    w_hard_cap : float
        Hard cap violation weight.
    fan_kw_per_level : float
        Fan power (kW/level).
    pad_kw_on : float
        Pad power (kW).
    kwh_price : float
        Electricity price (¥/kWh).
    area_m2 : float
        Floor area (m²).
    """

    horizons: List[float] = field(default_factory=lambda: [300.0, 600.0])
    w_track: float = 1.0
    w_energy: float = 80.0
    w_light: float = 1.0
    w_constraint: float = 10.0
    w_hard_cap: float = 100.0
    fan_kw_per_level: float = 2.0
    pad_kw_on: float = 1.0
    kwh_price: float = 0.6534
    area_m2: float = 28.0 * 32.0


class PSMPC:
    """Strategy-selection MPC.

    At each control step, evaluates all action strategies over
    multiple prediction horizons, builds a cost matrix, and selects
    the strategy with minimum cumulative cost.

    Parameters
    ----------
    config : PSMPCConfig
        Controller configuration.
    target_fn : callable, optional
        Function(time) -> [low, high, hard_low, hard_high, cap_high].
    """

    def __init__(
        self,
        config: Optional[PSMPCConfig] = None,
        target_fn: Optional[Callable[[float], List[float]]] = None,
    ):
        self.cfg = config or PSMPCConfig()
        self.target_fn = target_fn
        self.control_group = CONTROL_GROUP
        self.n_actions = CONTROL_GROUP.shape[0]

    def run(self, env: GreenhouseModel) -> Dict:
        """Run PS-MPC over the full disturbance dataset."""
        step_idx = self._build_step_indices(env.time)
        n_ctrl = len(step_idx)

        x_traj = [env.x0]
        u_traj = np.zeros((n_ctrl, 5))
        targets = []
        x = env.x0

        it = tqdm(range(n_ctrl), desc="PS-MPC rolling", unit="step")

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
        """Multi-horizon strategy evaluation.

        Builds a cost matrix: rows = horizon steps, cols = actions.
        Returns (best_action, next_state).
        """
        n_horizons = len(self.cfg.horizons)
        cost_matrix = np.zeros((n_horizons, self.n_actions))
        state_matrix = np.zeros((n_horizons + 1, self.n_actions))
        state_matrix[0, :] = x0

        for h_idx, dt in enumerate(self.cfg.horizons):
            for a in range(self.n_actions):
                u = self.control_group[a]
                y0 = float(state_matrix[h_idx, a])
                x_next = env.step(y0, t0 + sum(self.cfg.horizons[:h_idx]), u, d)

                cost = self._action_cost(x_next, u, d, env, target)
                cost_matrix[h_idx, a] = cost
                state_matrix[h_idx + 1, a] = x_next

        # Sum costs across horizons for each action
        total_costs = cost_matrix.sum(axis=0)
        best_idx = int(np.argmin(total_costs))
        return self.control_group[best_idx], float(state_matrix[1, best_idx])

    def _action_cost(self, x_next: float, u: np.ndarray, d: np.ndarray, env, target: List[float]) -> float:
        """Compute cost for a single action."""
        low, high, hard_low, hard_high, cap_high = target
        penalty = max(0, x_next - high) ** 2 + max(0, low - x_next) ** 2
        constraint = max(0, x_next - hard_high) ** 2 + max(0, hard_low - x_next) ** 2
        cap_violation = max(0, x_next - cap_high) ** 2

        u3, u4 = u[2], u[3]
        p = env.p
        tao_covPAR = (
            p["tao_GlobPAR"] * (1.0 - u3) * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * u4 * (1.0 - u3)
            + p["tao_GlobPAR"] * p["inner_screen_transmittance"] * u3 * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * p["inner_screen_transmittance"] * u3 * u4
        )
        glob_par = d[3] * tao_covPAR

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
