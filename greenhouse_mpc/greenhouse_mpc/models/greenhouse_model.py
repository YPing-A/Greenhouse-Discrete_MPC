"""
Greenhouse Physical ODE Model
==============================

First-principles energy-balance model of greenhouse indoor temperature
dynamics. The model is based on the heat balance equation:

    dT_in/dt = Q / (rho * c_p * h_air)

where Q is the net heat flux from radiation, ventilation, pad cooling,
and evapotranspiration components.

State
-----
x = [T_in]  — Indoor air temperature (°C), 1-dimensional

Disturbances
------------
d = [T_out, RH_out, RH_in, I_Glob]
    T_out : outdoor temperature (°C)
    RH_out : outdoor relative humidity (%)
    RH_in : indoor relative humidity (%)
    I_Glob : global solar radiation (W/m²)

Control actions
---------------
u = [u1, u2, u3, u4, u5]
    u1 : fan speed level [0, 2]  (0=off, 1=low, 2=high)
    u2 : pad/fog system [0, 1]
    u3 : inner shading screen [0, 1]
    u4 : outer shading screen [0, 1]
    u5 : roof vent opening [0, 1]
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Default physical parameters (calibrated for a specific greenhouse)
# ---------------------------------------------------------------------------
# These parameters describe a 32×28 m Venlo-type greenhouse with a
# strawberry canopy. Calibration was performed against sensor data from
# 2023-09 to 2024-02.

DEFAULT_PARAMS: Dict[str, float] = {
    # Air properties
    "ro": 1.2,  # air density (kg/m³)
    "h_air": 7.0,  # average greenhouse height (m)
    "c_p": 1005.0,  # specific heat capacity of air (J/(kg·K))
    "P": 101325.0,  # atmospheric pressure (Pa)
    "R_a": 287.0,  # gas constant for dry air (J/(kg·K))
    "R_v": 461.5,  # gas constant for water vapor (J/(kg·K))
    # Geometry
    "A_Flr": 32 * 28,  # floor area (m²)
    "A_Cov": 16 * 28 * 2 * np.sqrt(1.2**2 + 2**2),  # cover area (m²)
    "A_s": (
        16 * 28 * 2 * np.sqrt(1.2**2 + 2**2) / (32 * 28) * 0.3065732500541557
    ),  # effective sunlit area ratio
    "A_side": 32.0 * 1.8 * 0.4907650212000715,  # side vent area (m²)
    "h_side": 1.1,  # side vent height (m)
    "A_roof": (
        2 * 1 * (8 * 6 * 2 + 6) / 10.0 * 0.5241821765122272
    ),  # roof vent area (m²)
    "h_roof": 6.75,  # roof vent height (m)
    "A_i": 0.45,  # infiltration area ratio
    "Vent_fan": 8000 / 3600,  # fan ventilation rate (m³/s)
    # Radiation coefficients
    "yit_GlobAir": 0.15,  # fraction of global radiation absorbed by air
    "tao_GlobPAR": 0.8425909928204053,  # PAR transmissivity of cover
    "ro_GlobPAR": 0.08,  # PAR reflectivity of cover
    "ro_covout": 0.05,  # outer screen reflectivity
    "ro_covin": 0.06,  # inner screen reflectivity
    "yit_GlobPAR": 0.4769119524092148,  # PAR absorption efficiency of canopy
    "thit_GlobNIR": 0.4,  # NIR transmission coefficient
    "K1_PAR": 0.5,  # extinction coefficient for PAR (upper)
    "K2_PAR": 0.6,  # extinction coefficient for PAR (lower)
    "yi_i": 0.95,  # view factor (inside)
    "yi_j": 0.84,  # view factor (outside)
    "F_ij": 1.0,  # radiation configuration factor
    "dett": 5.67e-8,  # Stefan-Boltzmann constant (W/(m²·K⁴))
    "tao_ShSCrNIR1": 0.2,  # NIR transmissivity of outer screen
    "tao_ShSCrNIR2": 0.3,  # NIR transmissivity of inner screen
    "ro_CanNIR": 0.3,  # NIR reflectivity of canopy
    "ro_FlrPARFla": 0.2,  # floor PAR reflectivity (direct)
    "ro_CanPAR": 0.15,  # canopy PAR reflectivity
    "a_GhPAR": 0.05,  # greenhouse PAR absorptivity
    "a_GhNIR": 0.2,  # greenhouse NIR absorptivity
    "ro_FlrPARAb": 0.699139536070679,  # floor PAR reflectivity (diffuse)
    # Ventilation coefficients
    "C_dside": 0.65,  # discharge coefficient for side vents
    "C_droof": 0.65,  # discharge coefficient for roof vents
    "g": 9.8,  # gravitational acceleration (m/s²)
    # Evapotranspiration
    "det_H": 2.45e6,  # latent heat of vaporization (J/kg)
    "lambd": 2.5e6,  # heat of evaporation (J/kg)
    "VEC_CanAir": 2.5625848872192813e-9,  # vapor exchange coefficient
    "A": 1.6e-5,  # conversion factor
    "M_Water": 0.018,  # molar mass of water (kg/mol)
    "A_Co2": 1.517,  # CO₂ exchange coefficient
    "LAI": 0.6,  # leaf area index (m²/m²)
    # Calibration gains (fitted against long-period measured data)
    "fan_efficiency_gain": 0.00543556893811421,
    "k_par_sun": 0.6864447612667275,
    "k_mech_air": 0.9870676189800961,
    "k_nir_sun": 0.9092401670640738,
    "k_ventilation": 0.5396912336910554,
    "k_latent": 0.2851805817672075,
    "inner_screen_transmittance": 0.3561855905630678,
    "outer_screen_transmittance": 0.2656245294759941,
    "cover_nir_transmittance": 0.3997471957986027,
    "pad_air_coeff": 1.0257247671291274,
}

# Legacy parameter aliases for backward compatibility with older notebooks/scripts.
_PARAM_ALIASES: Dict[str, str] = {
    "fan_efficiency_gain": "yit_fan_rate",
    "k_par_sun": "params2",
    "k_mech_air": "params3",
    "k_nir_sun": "params4",
    "k_ventilation": "params5",
    "k_latent": "params6",
    "inner_screen_transmittance": "tao_covin",
    "outer_screen_transmittance": "tao_covout",
    "cover_nir_transmittance": "tao_CovNIR",
    "pad_air_coeff": "H_padAir_coeff",
}


def _normalize_params(params: Dict[str, float]) -> Dict[str, float]:
    """Ensure both canonical and legacy parameter keys are available."""
    out = dict(params)
    for canonical, legacy in _PARAM_ALIASES.items():
        if legacy in out:
            out[canonical] = out[legacy]
        elif canonical in out:
            out[legacy] = out[canonical]
    return out


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class GreenhouseConfig:
    """Configuration for the greenhouse model.

    Parameters
    ----------
    data_path : str, optional
        Path to CSV/Excel weather data file. Falls back to synthetic data
        if file is missing or unreadable.
    params : dict, optional
        Override individual physical parameters (keys must match DEFAULT_PARAMS).
    """

    data_path: str = ""
    params: Dict[str, float] = field(default_factory=dict)

    def resolve_params(self) -> Dict[str, float]:
        merged = dict(DEFAULT_PARAMS)
        merged.update(self.params)
        return _normalize_params(merged)


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

_SYNTHETIC_TIME_STEP = 300.0  # 5 minutes


def _generate_synthetic_data(n_hours: int = 72) -> pd.DataFrame:
    """Generate synthetic weather data when real data is unavailable."""
    dt = _SYNTHETIC_TIME_STEP
    N = int(n_hours * 3600 / dt) + 1
    t = np.arange(N) * dt

    T_out = 18 + 8 * np.sin(2 * np.pi * (t / (24 * 3600.0) - 0.2))
    RH_out = 60 + 20 * np.sin(2 * np.pi * (t / (24 * 3600.0) + 0.1))
    RH_in = np.clip(RH_out - 5.0, 0, 100)
    day_frac = (t % (24 * 3600.0)) / (24 * 3600.0)
    I_Glob = np.maximum(0, 900 * np.sin(np.pi * day_frac))

    return pd.DataFrame(
        {
            "time": t,
            "T_out": T_out,
            "RH_out": RH_out,
            "RH_in": RH_in,
            "I_Glob": I_Glob,
        }
    )


def _load_weather_data(data_path: str) -> pd.DataFrame:
    """Attempt to load weather data from file, falling back to synthetic.

    Expected CSV/Excel columns (case-insensitive):
        - time or realtime (elapsed seconds or datetime)
        - airtem (outdoor temperature, °C)
        - airhum (outdoor relative humidity, %)
        - solarall or solarpar (global solar radiation, W/m²)
    """
    if not data_path or not os.path.exists(data_path) or os.path.getsize(data_path) == 0:
        reason = "not found" if not data_path else "empty or missing"
        print(f"[WARN] Data file {reason}; using synthetic data.")
        return _generate_synthetic_data()

    # Try multiple readers
    readers = [
        pd.read_csv,
        lambda p: pd.read_csv(p, engine="python", sep=None, encoding="utf-8-sig"),
        pd.read_excel,
    ]

    for reader in readers:
        try:
            df = reader(data_path)
            parsed = _normalize_weather_columns(df)
            if parsed is not None and len(parsed) > 0:
                print(f"[INFO] Loaded data from {os.path.abspath(data_path)}; shape={parsed.shape}")
                return parsed
        except Exception:
            continue

    print(f"[WARN] Could not parse {os.path.abspath(data_path)}; using synthetic data.")
    return _generate_synthetic_data()


def _normalize_weather_columns(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Map arbitrary column names to the standard schema."""
    cols = {c.lower(): c for c in df.columns}

    # --- Extract time ---
    time_sec = None
    if "time" in cols:
        tcol = cols["time"]
        t_numeric = pd.to_numeric(df[tcol], errors="coerce")
        if t_numeric.notna().sum() > 0:
            time_sec = t_numeric.values

    if time_sec is None and "realtime" in cols:
        rt = pd.to_datetime(df[cols["realtime"]], errors="coerce", utc=True)
        if rt.notna().sum() > 0:
            t0 = rt.dropna().iloc[0]
            time_sec = (rt - t0).dt.total_seconds().values

    if time_sec is None:
        return None

    # --- Extract sensors ---
    if "airtem" not in cols or "airhum" not in cols:
        return None

    T_out = pd.to_numeric(df[cols["airtem"]], errors="coerce").values
    RH_out = pd.to_numeric(df[cols["airhum"]], errors="coerce").values

    I_Glob = None
    if "solarall" in cols:
        I_Glob = pd.to_numeric(df[cols["solarall"]], errors="coerce").values
    if (I_Glob is None or np.all(~np.isfinite(I_Glob))) and "solarpar" in cols:
        I_Glob = pd.to_numeric(df[cols["solarpar"]], errors="coerce").values
    if I_Glob is None:
        return None

    RH_in = np.clip(RH_out - 5.0, 0.0, 100.0)

    out = pd.DataFrame(
        {
            "time": time_sec,
            "T_out": T_out,
            "RH_out": RH_out,
            "RH_in": RH_in,
            "I_Glob": I_Glob,
        }
    )
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = (
        out.dropna()
        .sort_values("time")
        .drop_duplicates("time")
        .reset_index(drop=True)
    )
    return out if len(out) > 0 else None


# ---------------------------------------------------------------------------
# Core model
# ---------------------------------------------------------------------------


class GreenhouseModel:
    """First-principles greenhouse temperature dynamics model.

    Parameters
    ----------
    data_path : str, optional
        Path to CSV/Excel weather data. Falls back to synthetic.
    params : dict, optional
        Override individual physical parameters.

    Attributes
    ----------
    p : Dict[str, float]
        Physical parameters (merged defaults + overrides).
    time : np.ndarray
        Time stamps (seconds from start) for the loaded disturbance data.
    disturb : np.ndarray, shape (N, 4)
        Disturbance matrix: [T_out, RH_out, RH_in, I_Glob].
    x0 : float
        Initial indoor temperature (°C).
    """

    def __init__(
        self,
        data_path: str = "",
        params: Optional[Dict[str, float]] = None,
    ):
        cfg = GreenhouseConfig(data_path=data_path, params=params or {})
        self.p = cfg.resolve_params()
        self.df = _load_weather_data(data_path)
        self.time = self.df["time"].values.astype(float)
        self.disturb = self.df[["T_out", "RH_out", "RH_in", "I_Glob"]].values.astype(float)
        self.x0 = 27.4  # default initial temperature

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(
        self,
        x: float,
        t_current: float,
        u: np.ndarray,
        d: Optional[np.ndarray] = None,
    ) -> float:
        """Simulate one time step forward.

        Parameters
        ----------
        x : float
            Current indoor temperature (°C).
        t_current : float
            Current time (seconds from start).
        u : array_like, shape (5,)
            Control action vector [u1, u2, u3, u4, u5].
        d : array_like, shape (4,), optional
            Disturbance vector. If None, uses nearest from loaded data.

        Returns
        -------
        float
            Indoor temperature at next time step (°C).
        """
        dt = self._find_next_dt(t_current)
        if d is None:
            d = self._nearest_disturbance(t_current)

        sol = solve_ivp(
            lambda t, x_: self.ode(t, x_, u, d),
            (t_current, t_current + dt),
            np.array([x], dtype=float),
            method="RK45",
            rtol=5e-6,
            atol=1e-8,
            max_step=dt,
        )
        return float(sol.y[0, -1])

    def simulate_open_loop(
        self,
        u_seq: np.ndarray,
        x0: Optional[float] = None,
    ) -> np.ndarray:
        """Simulate the system trajectory given an action sequence.

        Parameters
        ----------
        u_seq : np.ndarray, shape (N, 5)
            Sequence of control actions.
        x0 : float, optional
            Initial temperature. Defaults to self.x0.

        Returns
        -------
        np.ndarray, shape (N+1,)
            Temperature trajectory.
        """
        if x0 is None:
            x0 = self.x0
        traj = [x0]
        x = x0
        n_steps = min(len(u_seq), len(self.time) - 1)
        for k in range(n_steps):
            t0 = float(self.time[k])
            d = self.disturb[k]
            sol = solve_ivp(
                lambda t, x_: self.ode(t, x_, u_seq[k], d),
                (t0, t0 + (self.time[k + 1] - self.time[k])),
                np.array([x], dtype=float),
                method="RK45",
                rtol=5e-6,
                atol=1e-8,
            )
            x = float(sol.y[0, -1])
            traj.append(x)
        return np.array(traj)

    # ------------------------------------------------------------------
    # ODE and physics
    # ------------------------------------------------------------------

    def ode(
        self,
        t: float,
        x: np.ndarray,
        u: np.ndarray,
        d: np.ndarray,
    ) -> np.ndarray:
        """Compute the time derivative of indoor temperature.

        This is the core physics model implementing the energy balance:
            dT_in/dt = Q / (ρ · c_p · h_air)

        where Q = Q_rad + Q_vent + Q_pad + Q_evap.

        Parameters
        ----------
        t : float
            Current time (unused in autonomous model, kept for solver API).
        x : np.ndarray, shape (1,)
            State: [T_in].
        u : np.ndarray, shape (5,)
            Actions: [u1, u2, u3, u4, u5].
        d : np.ndarray, shape (4,)
            Disturbances: [T_out, RH_out, RH_in, I_Glob].

        Returns
        -------
        np.ndarray, shape (1,)
            Time derivative dT_in/dt.
        """
        p = self.p
        T_in = float(x[0])
        T_out = float(d[0])
        RH_out = float(d[1]) / 100.0
        RH_in = float(d[2]) / 100.0
        I_Glob = float(d[3])

        u = np.asarray(u, dtype=float).ravel()
        u = np.pad(u, (0, max(0, 5 - len(u))), constant_values=0.0)[:5]
        u1, u2, u3, u4, u5 = u

        # --- Fan efficiency (piecewise linear) ---
        if u1 <= 0:
            yit_fan = 0.0
        elif u1 <= 1.0:
            yit_fan = 5.166692879294297 * u1
        else:
            yit_fan = 5.166692879294297 + (6.062774403743111 - 5.166692879294297) * (u1 - 1.0)
        yit_fan *= p["fan_efficiency_gain"]

        # --- Screen transmissivity ---
        tao_covPAR = (
            p["tao_GlobPAR"] * (1.0 - u3) * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * u4 * (1.0 - u3)
            + p["tao_GlobPAR"] * p["inner_screen_transmittance"] * u3 * (1.0 - u4)
            + p["tao_GlobPAR"] * p["outer_screen_transmittance"] * p["inner_screen_transmittance"] * u3 * u4
        )
        tao_ShSCrNIR = (
            (1.0 - u3) * (1.0 - u4)
            + p["tao_ShSCrNIR1"] * u4 * (1.0 - u3)
            + p["tao_ShSCrNIR2"] * u3 * (1.0 - u4)
            + p["tao_ShSCrNIR1"] * p["tao_ShSCrNIR2"] * u3 * u4
        )

        # --- Natural ventilation ---
        T_in_safe = max(T_in, 1e-6)
        f_ventside = p["C_dside"] * p["A_side"] * np.sqrt(
            max(0.0, 2.0 * p["g"] * p["h_side"] * abs(T_out - T_in) / T_in_safe)
        )
        f_ventroof = -p["C_droof"] * p["A_roof"] * np.sqrt(
            max(0.0, 2.0 * p["g"] * p["h_roof"] * abs(T_out - T_in) / T_in_safe)
        )
        f_vent = (f_ventside + u5 * f_ventroof) / p["A_Flr"]

        # --- Mechanical ventilation (pad & fan) ---
        Q_pad = p["Vent_fan"] * yit_fan
        f_pad = Q_pad / p["A_Flr"]

        # Pad efficiency
        T_w = T_out - (1.0 - RH_out) * (0.0005 * T_out**2 + 0.15 * T_out + 1.6)
        denom = T_out - T_w
        yit_pad = 0.0 if denom == 0 else (T_out - T_in) / denom
        yit_pad *= u2

        # --- Radiation balance ---
        x_pad_dummy = 0.0
        if (p["P"] - RH_out * self._saturation_pressure(T_out)) != 0:
            x_pad_dummy = (
                0.622
                * (RH_out * self._saturation_pressure(T_out))
                / (p["P"] - RH_out * self._saturation_pressure(T_out))
            )
        x_out_val = 0.048508341791319

        R_PARGh = (1.0 - p["yit_GlobAir"]) * tao_covPAR * I_Glob * p["yit_GlobPAR"]
        R_PARSun = p["A_s"] * I_Glob * tao_covPAR
        R_PARFlrCan = (
            R_PARGh
            * np.exp(-p["K1_PAR"] * p["LAI"])
            * p["ro_FlrPARFla"]
            * (1.0 - p["ro_CanPAR"])
            * (1.0 - np.exp(-p["K2_PAR"] * p["LAI"]))
        )
        R_FlaSun = R_PARGh * p["ro_FlrPARAb"]
        R_CanCovin = 0.0
        R_PARSunCan = p["k_par_sun"] * (R_PARSun + R_PARFlrCan - R_FlaSun + R_CanCovin)
        R_NIRSunCan = p["k_nir_sun"] * I_Glob * p["cover_nir_transmittance"] * tao_ShSCrNIR * (1.0 - p["ro_CanNIR"])

        # --- Heat fluxes ---
        H_vent = (
            p["k_ventilation"]
            * p["ro"]
            * p["c_p"]
            * f_vent
            * (T_out - T_in)
            * (1.0 - min(u1, 2.0) / 2.0)
        )
        H_padAir = (
            p["pad_air_coeff"]
            * f_pad
            * (
                p["ro"] * p["c_p"] * T_out
                - p["det_H"] * p["ro"] * (yit_pad * (x_pad_dummy - x_out_val))
            )
            * (1.0 - u2)
        )
        H_MechAir = p["k_mech_air"] * f_pad * p["ro"] * p["c_p"] * T_in * u2
        L_CanAir = (
            p["k_latent"]
            * p["VEC_CanAir"]
            * (
                self._saturation_pressure(T_in, simple=True)
                - RH_in * self._saturation_pressure(T_in, simple=False)
            )
            * p["lambd"]
        )

        # Net heat flux
        Q = R_PARSunCan - R_NIRSunCan + H_vent - H_padAir - H_MechAir - L_CanAir
        dT_dt = Q / (p["ro"] * p["c_p"] * p["h_air"])
        return np.array([float(dT_dt)], dtype=float)

    # ------------------------------------------------------------------
    # Disturbance lookup
    # ------------------------------------------------------------------

    def _find_next_dt(self, t_current: float) -> float:
        """Find the next sampling interval from the time vector."""
        idx = np.searchsorted(self.time, t_current)
        if idx >= len(self.time) - 1:
            return self.time[-1] - self.time[-2] if len(self.time) > 1 else _SYNTHETIC_TIME_STEP
        return float(self.time[idx + 1] - self.time[idx])

    def _nearest_disturbance(self, t_current: float) -> np.ndarray:
        """Get the disturbance vector nearest to a given time."""
        idx = np.searchsorted(self.time, t_current)
        idx = min(idx, len(self.disturb) - 1)
        return self.disturb[idx]

    def generate_proxy_measurement(self) -> np.ndarray:
        """Generate a proxy indoor temperature trajectory with zero control actions.

        Useful for validation / baselining.
        """
        x = self.x0
        traj = [x]
        for k in range(len(self.time) - 1):
            d = self.disturb[k]
            t0, t1 = float(self.time[k]), float(self.time[k + 1])
            try:
                sol = solve_ivp(
                    lambda t, x_: self.ode(t, x_, np.zeros(5), d),
                    (t0, t1),
                    np.array([x], dtype=float),
                    method="RK45",
                    rtol=5e-6,
                    atol=1e-8,
                    max_step=(t1 - t0),
                )
                x = float(sol.y[0, -1])
            except Exception:
                pass
            traj.append(x)
        return np.array(traj)

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _saturation_pressure(T: float, simple: bool = False) -> float:
        """Compute saturation vapor pressure (Pa)."""
        if simple:
            return 611.21 * np.exp(17.502 * T / (T + 240.97))
        return 610.78 * np.exp(17.2694 * T / (T + 238.3))
