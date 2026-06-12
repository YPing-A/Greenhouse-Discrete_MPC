"""
Continuous MPC — scipy.optimize-based real-time optimisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from tqdm import tqdm

from greenhouse_mpc.models.greenhouse_model import GreenhouseModel


@dataclass
class MPCConfig:
    """Configuration for the continuous MPC solver.

    Parameters
    ----------
    dt : float
        Control sampling interval (seconds).
    horizon_steps : int
        Prediction horizon length (number of steps).
    w_track : float
        Weight on tracking error (soft target band).
    w_energy : float
        Weight on energy cost.
    w_light : float
        Weight on light maximisation (negative sign in cost).
    w_soft_box : float
        Weight on soft box constraint violations.
    w_hard_cap : float
        Weight on hard cap violations.
    w_slew : float
        Weight on control slew rate penalty.
    fan_kw_per_level : float
        Power consumption per fan speed level (kW).
    pad_kw_on : float
        Power consumption of pad system when on (kW).
    kwh_price : float
        Electricity price (¥/kWh).
    area_m2 : float
        Greenhouse floor area (m²).
    max_iter : int
        Maximum iterations for the optimiser.
    tol : float
        Optimiser convergence tolerance.
    verbose : bool
        Print optimiser progress.
    action_bounds : list of tuples, optional
        Bounds for each action dimension. Defaults to
        [(0, 2), (0, 1), (0, 1), (0, 1), (0, 1)].
    """

    dt: float = 300.0
    horizon_steps: int = 3
    w_track: float = 1.0
    w_energy: float = 50.0
    w_light: float = 1.0
    w_soft_box: float = 1.0
    w_hard_cap: float = 100.0
    w_slew: float = 0.2
    fan_kw_per_level: float = 2.0
    pad_kw_on: float = 1.0
    kwh_price: float = 0.6534
    area_m2: float = 28.0 * 32.0
    max_iter: int = 120
    tol: float = 1e-4
    verbose: bool = False
    action_bounds: Tuple[Tuple[float, float], ...] = field(
        default_factory=lambda: ((0, 2), (0, 1), (0, 1), (0, 1), (0, 1))
    )


class ContinuousMPC:
    """Continuous-action MPC using scipy SLSQP optimisation.

    At each step, the controller solves a constrained nonlinear
    optimisation problem over the control horizon, minimising a
    cost function that includes tracking error, energy, light
    maximisation, and constraint penalties.

    Parameters
    ----------
    config : MPCConfig
        Controller configuration.
    target_fn : callable, optional
        Function(time) -> [low, high, hard_low, hard_high, cap_high].
        If None, uses a default static target [18, 28, 5, 30, 30].
    """

    def __init__(
        self,
        config: Optional[MPCConfig] = None,
        target_fn: Optional[Callable[[float], List[float]]] = None,
    ):
        self.cfg = config or MPCConfig()
        self.target_fn = target_fn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        env: GreenhouseModel,
        x0: Optional[float] = None,
    ) -> Dict:
        """Run the full MPC rollout over the entire disturbance dataset.

        Parameters
        ----------
        env : GreenhouseModel
            The greenhouse environment/model.
        x0 : float, optional
            Initial indoor temperature. Defaults to env.x0.

        Returns
        -------
        dict with keys:
            time : np.ndarray — control step times
            x_traj : np.ndarray — realised temperature trajectory
            u_traj : np.ndarray — applied control actions
            target_low, target_high : np.ndarray — target bands
            cost_total : float — total accumulated cost
            parts : pd.DataFrame — per-step cost breakdown
        """
        if x0 is None:
            x0 = env.x0

        # Build step indices at the controller sampling rate
        step_idx = self._build_step_indices(env.time, self.cfg.dt)
        n_ctrl = len(step_idx)

        x_traj = [x0]
        u_traj = np.zeros((n_ctrl, 5))
        targets = []
        parts_list = []
        x = x0
        u_prev = np.zeros(5)

        it = tqdm(range(n_ctrl), desc="MPC rolling", unit="step")

        for j in it:
            k = step_idx[j]
            t_now = float(env.time[k])
            d_now = env.disturb[k]

            # Get target
            target = self._get_target(t_now)
            targets.append(target)

            # Optimise
            u_opt = self._solve(env, t_now, x, d_now, target, u_prev)
            u_traj[j] = u_opt

            # Apply first action and step
            x_next = env.step(x, t_now, u_opt, d_now)
            x_traj.append(x_next)

            # Cost breakdown
            parts = self._compute_cost_parts(env, x, u_opt, u_prev, target, d_now)
            parts_list.append(parts)

            x = x_next
            u_prev = u_opt.copy()

        # Build result
        return self._assemble_result(
            env, step_idx, x_traj, u_traj, targets, parts_list
        )

    # ------------------------------------------------------------------
    # Optimisation core
    # ------------------------------------------------------------------

    def _solve(
        self,
        env: GreenhouseModel,
        t0: float,
        x0: float,
        d0: np.ndarray,
        target: List[float],
        u_prev: np.ndarray,
    ) -> np.ndarray:
        """Solve one MPC optimisation problem."""
        H = self.cfg.horizon_steps
        n_u = 5

        def _cost(decision: np.ndarray) -> float:
            u_seq = decision.reshape(H, n_u)
            cost = 0.0
            x_sim = x0
            for h in range(H):
                u = u_seq[h]
                # Simulate one step
                x_next = env.step(x_sim, t0 + h * self.cfg.dt, u, d0)

                # Tracking cost (soft target band)
                low, high, hard_low, hard_high, cap_high = target
                tracking_err = max(0.0, x_next - high) ** 2 + max(0.0, low - x_next) ** 2
                soft_box_err = max(0.0, x_next - hard_high) ** 2 + max(0.0, hard_low - x_next) ** 2
                hard_cap_err = max(0.0, x_next - cap_high) ** 2

                cost += (
                    self.cfg.w_track * tracking_err
                    + self.cfg.w_soft_box * soft_box_err
                    + self.cfg.w_hard_cap * hard_cap_err
                    + self.cfg.w_energy * self._energy_cost(u)
                    - self.cfg.w_light * self._light_gain(env, u, d0)
                )

                # Slew rate penalty
                if h == 0:
                    cost += self.cfg.w_slew * np.sum((u - u_prev) ** 2)
                else:
                    cost += self.cfg.w_slew * np.sum((u - u_seq[h - 1]) ** 2)

                x_sim = x_next
            return cost

        # Initial guess (repeat previous action)
        u0 = np.tile(u_prev, H)

        # Bounds
        bounds = self.cfg.action_bounds * H

        result = minimize(
            _cost,
            u0,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": self.cfg.max_iter, "ftol": self.cfg.tol, "disp": self.cfg.verbose},
        )
        u_opt = result.x[:n_u]
        return np.clip(u_opt, [b[0] for b in self.cfg.action_bounds], [b[1] for b in self.cfg.action_bounds])

    # ------------------------------------------------------------------
    # Cost components
    # ------------------------------------------------------------------

    def _energy_cost(self, u: np.ndarray) -> float:
        """Compute energy cost for a single control action (¥/m²)."""
        fan_kw = np.sum(u[0] * self.cfg.fan_kw_per_level)
        pad_kw = u[1] * self.cfg.pad_kw_on
        kwh = (fan_kw + pad_kw) * self.cfg.dt / 3600.0
        return kwh * self.cfg.kwh_price / self.cfg.area_m2

    def _light_gain(self, env: GreenhouseModel, u: np.ndarray, d: np.ndarray) -> float:
        """Compute PAR light transmitted into the greenhouse."""
        u3, u4 = u[2], u[3]
        p = env.p
        tao = (
            p["tao_GlobPAR"] * (1.0 - u3) * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * u4 * (1.0 - u3)
            + p["tao_GlobPAR"] * p["inner_screen_transmittance"] * u3 * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * p["inner_screen_transmittance"] * u3 * u4
        )
        return d[3] * tao

    def _compute_cost_parts(
        self,
        env: GreenhouseModel,
        x: float,
        u: np.ndarray,
        u_prev: np.ndarray,
        target: List[float],
        d: np.ndarray,
    ) -> Dict[str, float]:
        """Compute a detailed breakdown of the cost for logging."""
        low, high, hard_low, hard_high, cap_high = target
        track = (
            self.cfg.w_track
            * (max(0.0, x - high) ** 2 + max(0.0, low - x) ** 2)
        )
        soft_box = (
            self.cfg.w_soft_box
            * (max(0.0, x - hard_high) ** 2 + max(0.0, hard_low - x) ** 2)
        )
        hard_cap = self.cfg.w_hard_cap * max(0.0, x - cap_high) ** 2
        energy = self.cfg.w_energy * self._energy_cost(u)
        light = -self.cfg.w_light * self._light_gain(env, u, d)
        slew = self.cfg.w_slew * np.sum((u - u_prev) ** 2)
        return {"track": track, "soft_box": soft_box, "hard_cap": hard_cap, "energy": energy, "light": light, "slew": slew}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_target(self, t_now: float) -> List[float]:
        if self.target_fn is not None:
            return self.target_fn(t_now)
        return [18, 28, 5, 30, 30]  # default

    @staticmethod
    def _build_step_indices(times: np.ndarray, dt: float) -> List[int]:
        """Build indices at the controller sampling rate."""
        idxs = [0]
        for k in range(1, len(times)):
            if times[k] - times[idxs[-1]] >= dt - 1e-6:
                idxs.append(k)
        if idxs[-1] != len(times) - 1:
            idxs.append(len(times) - 1)
        return sorted(set(idxs))

    def _assemble_result(
        self,
        env: GreenhouseModel,
        step_idx: List[int],
        x_traj: List[float],
        u_traj: np.ndarray,
        targets: List[List[float]],
        parts_list: List[Dict],
    ) -> Dict:
        """Assemble the final result dictionary."""
        # Map control-step times to real timestamps
        ctrl_times = [float(env.time[i]) for i in step_idx]
        x_arr = np.array(x_traj)
        targets_arr = np.array(targets)

        result = {
            "time_ctrl": ctrl_times,
            "time": env.time,
            "x_traj": x_arr,
            "u_traj": u_traj,
            "target_low": targets_arr[:, 0],
            "target_high": targets_arr[:, 1],
            "hard_low": targets_arr[:, 2],
            "hard_high": targets_arr[:, 3],
            "cap_high": targets_arr[:, 4],
            "cost_total": sum(p["track"] + p["soft_box"] + p["hard_cap"] + p["energy"] + p["light"] + p["slew"] for p in parts_list),
            "parts": pd.DataFrame(parts_list) if parts_list else pd.DataFrame(),
        }
        return result
