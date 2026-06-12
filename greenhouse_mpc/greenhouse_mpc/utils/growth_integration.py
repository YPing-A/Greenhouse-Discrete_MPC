"""
Growth Integration Runner
=========================

Integrates MPC-controlled greenhouse temperature trajectories with
the strawberry growth simulator. This enables assessment of how
different control strategies affect crop yield.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from greenhouse_mpc.controllers.continuous_mpc import ContinuousMPC, MPCConfig
from greenhouse_mpc.controllers.onoff_mpc import OnOffMPC, OnOffMPCConfig
from greenhouse_mpc.controllers.ps_mpc import PSMPC, PSMPCConfig
from greenhouse_mpc.models.greenhouse_model import GreenhouseModel
from greenhouse_mpc.models.strawberry_model import StrawberryGrowthSimulator


@dataclass
class IntegrationConfig:
    """Configuration for the growth integration runner.

    Parameters
    ----------
    mpc_step_seconds : float
        MPC control interval (seconds). Default 300 (5 min).
    daily_hours : list of int
        Hours of the day that define "daytime".
    temp_col_name : str
        Column name for temperature in the MPC output.
    lai_function : callable, optional
        Function(day) -> LAI. Defaults to a logistic growth curve.
    """

    mpc_step_seconds: float = 300.0
    daily_hours: Tuple[int, int] = (6, 18)
    lai_function: Optional[Callable[[int], float]] = None


class GrowthIntegrationRunner:
    """Runs MPC and feeds the resulting temperature into the strawberry model.

    Parameters
    ----------
    env : GreenhouseModel
        The greenhouse model.
    strawberry_sim : StrawberryGrowthSimulator
        The strawberry growth simulator.
    config : IntegrationConfig, optional
        Integration configuration.
    """

    def __init__(
        self,
        env: GreenhouseModel,
        strawberry_sim: StrawberryGrowthSimulator,
        config: Optional[IntegrationConfig] = None,
    ):
        self.env = env
        self.strawberry = strawberry_sim
        self.cfg = config or IntegrationConfig()

    def run_continuous_mpc(
        self,
        mpc_cfg: Optional[MPCConfig] = None,
        target_fn: Optional[Callable] = None,
    ) -> Dict:
        """Run Continuous MPC and integrate with strawberry growth."""
        mpc = ContinuousMPC(mpc_cfg, target_fn)
        result = mpc.run(self.env)
        self._integrate_temperature(result)
        return result

    def run_onoff_mpc(
        self,
        mpc_cfg: Optional[OnOffMPCConfig] = None,
        target_fn: Optional[Callable] = None,
    ) -> Dict:
        """Run On-Off MPC and integrate with strawberry growth."""
        mpc = OnOffMPC(mpc_cfg, target_fn)
        result = mpc.run(self.env)
        self._integrate_temperature(result)
        return result

    def run_ps_mpc(
        self,
        mpc_cfg: Optional[PSMPCConfig] = None,
        target_fn: Optional[Callable] = None,
    ) -> Dict:
        """Run PS-MPC and integrate with strawberry growth."""
        mpc = PSMPC(mpc_cfg, target_fn)
        result = mpc.run(self.env)
        self._integrate_temperature(result)
        return result

    # ------------------------------------------------------------------
    # Temperature integration
    # ------------------------------------------------------------------

    def _integrate_temperature(self, mpc_result: Dict) -> None:
        """Convert MPC trajectories into daily environmental inputs.

        Aggregates indoor temperature (T_min/T_max/T_avg) and transmitted
        daily solar radiation (MJ/m²/day) for the strawberry simulator.
        """
        ctrl_times = np.asarray(
            mpc_result.get("time_ctrl", mpc_result.get("time", [])),
            dtype=float,
        )
        x_traj = np.asarray(mpc_result["x_traj"], dtype=float)
        u_traj = mpc_result.get("u_traj")

        if len(ctrl_times) == 0:
            raise ValueError("MPC result must contain non-empty 'time_ctrl'.")

        # x_traj[0] is the initial state; realised temperatures after each
        # control step align with ctrl_times as x_traj[1:].
        if len(x_traj) == len(ctrl_times) + 1:
            indoor_temp = x_traj[1:]
        elif len(x_traj) == len(ctrl_times):
            indoor_temp = x_traj
        else:
            indoor_temp = x_traj[: len(ctrl_times)]

        day_seconds = 86400.0
        n_days = int(max(ctrl_times) // day_seconds) + 1

        t_min_list, t_max_list, t_avg_list = [], [], []
        sr_list, lai_list = [], []

        for d in range(n_days):
            start_s = d * day_seconds
            end_s = (d + 1) * day_seconds

            mask = (ctrl_times >= start_s) & (ctrl_times < end_s)
            day_temps = indoor_temp[mask]
            if len(day_temps) == 0:
                nearest_idx = int(np.argmin(np.abs(ctrl_times - (start_s + day_seconds / 2))))
                nearest_idx = min(nearest_idx, len(indoor_temp) - 1)
                day_temps = np.array([indoor_temp[nearest_idx]])

            t_min_list.append(float(np.min(day_temps)))
            t_max_list.append(float(np.max(day_temps)))
            t_avg_list.append(float(np.mean(day_temps)))

            sr_list.append(
                self._daily_transmitted_solar_mj(
                    ctrl_times=ctrl_times,
                    u_traj=u_traj,
                    day_start=start_s,
                    day_end=end_s,
                )
            )

            if self.cfg.lai_function is not None:
                lai_list.append(self.cfg.lai_function(d))
            else:
                lai_list.append(round(3.2 * (1 - np.exp(-(d + 1) / 30)), 2))

        self.strawberry.set_env_data(
            {
                "Sr_list": sr_list,
                "T_avg_list": t_avg_list,
                "T_max_list": t_max_list,
                "T_min_list": t_min_list,
                "LAI_list": lai_list,
            }
        )

    def _daily_transmitted_solar_mj(
        self,
        ctrl_times: np.ndarray,
        u_traj: Optional[np.ndarray],
        day_start: float,
        day_end: float,
    ) -> float:
        """Integrate transmitted PAR over one day into MJ/m²/day.

        Matches the notebook convention:
            Glob_par = dt * I_Glob * tao_covPAR / 1e6
        """
        mask = (ctrl_times >= day_start) & (ctrl_times < day_end)
        day_times = ctrl_times[mask]
        if len(day_times) == 0:
            return 0.0

        energy_j = 0.0
        for i, t_ctrl in enumerate(day_times):
            idx = int(np.searchsorted(self.env.time, t_ctrl))
            idx = min(idx, len(self.env.disturb) - 1)
            i_glob = float(self.env.disturb[idx, 3])

            if u_traj is not None:
                ctrl_idx = int(np.where(mask)[0][i])
                u = u_traj[min(ctrl_idx, len(u_traj) - 1)]
                tao = self._par_transmissivity(u)
            else:
                tao = float(self.env.p["tao_GlobPAR"])

            if i < len(day_times) - 1:
                dt = float(day_times[i + 1] - day_times[i])
            else:
                dt = float(self.cfg.mpc_step_seconds)

            energy_j += i_glob * tao * dt

        return energy_j / 1e6

    def _par_transmissivity(self, u: np.ndarray) -> float:
        """Compute transmitted PAR factor (tao_covPAR) from shading actions."""
        p = self.env.p
        u = np.asarray(u, dtype=float).ravel()
        u3 = u[2] if len(u) > 2 else 0.0
        u4 = u[3] if len(u) > 3 else 0.0
        return (
            p["tao_GlobPAR"] * (1.0 - u3) * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * u4 * (1.0 - u3)
            + p["tao_GlobPAR"] * p["inner_screen_transmittance"] * u3 * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * p["inner_screen_transmittance"] * u3 * u4
        )

    def run_strawberry(self) -> pd.DataFrame:
        """Run the strawberry growth simulation.

        Must be called after one of the ``run_*_mpc()`` methods.

        Returns
        -------
        pd.DataFrame
            Strawberry growth simulation results.
        """
        return self.strawberry.run_simulation()

    def compare_strategies(
        self,
        strategies: Dict[str, dict],
        mpc_cfgs: Optional[Dict[str, object]] = None,
        target_fn: Optional[Callable] = None,
    ) -> Dict[str, Dict]:
        """Run multiple MPC strategies and compare results.

        Parameters
        ----------
        strategies : dict
            Mapping of strategy name -> type string.
            e.g. {"Continuous": "continuous", "OnOff": "onoff", "PS-MPC": "ps"}
        mpc_cfgs : dict, optional
            Per-strategy config overrides.
        target_fn : callable, optional
            Target schedule function.

        Returns
        -------
        dict of str -> dict
            MPC results keyed by strategy name.
        """
        results = {}
        for name, strategy_type in strategies.items():
            cfg = (mpc_cfgs or {}).get(name, None)
            if strategy_type == "continuous":
                results[name] = self.run_continuous_mpc(cfg, target_fn)
            elif strategy_type == "onoff":
                results[name] = self.run_onoff_mpc(cfg, target_fn)
            elif strategy_type == "ps":
                results[name] = self.run_ps_mpc(cfg, target_fn)
            else:
                raise ValueError(f"Unknown strategy type: {strategy_type}")
        return results
