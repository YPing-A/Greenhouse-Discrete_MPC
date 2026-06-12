"""
Greenhouse model parameter estimation using least-squares fitting.

Fits nine calibration parameters against long-period measured indoor
temperature data from a Venlo-type greenhouse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import least_squares, OptimizeResult

# ---------------------------------------------------------------------------
# Default calibrated parameters (9 estimated + 1 fixed pad coefficient)
# ---------------------------------------------------------------------------

PAD_AIR_COEFF: float = 1.0257247671291274

DEFAULT_PARAMS: np.ndarray = np.array(
    [
        0.00543556893811421,   # fan_efficiency_gain
        0.6864447612667275,    # k_par_sun
        0.9870676189800961,    # k_mech_air
        0.9092401670640738,    # k_nir_sun
        0.5396912336910554,    # k_ventilation
        0.2851805817672075,    # k_latent
        0.3561855905630678,    # inner_screen_transmittance
        0.2656245294759941,    # outer_screen_transmittance
        0.3997471957986027,    # cover_nir_transmittance
    ],
    dtype=float,
)

PARAM_NAMES: Tuple[str, ...] = (
    "fan_efficiency_gain",
    "k_par_sun",
    "k_mech_air",
    "k_nir_sun",
    "k_ventilation",
    "k_latent",
    "inner_screen_transmittance",
    "outer_screen_transmittance",
    "cover_nir_transmittance",
)


@dataclass
class EstimationResult:
    """Container for parameter estimation outputs."""

    params_initial: np.ndarray
    params_estimated: np.ndarray
    y_observed: np.ndarray
    y_predicted_before: np.ndarray
    y_predicted_after: np.ndarray
    rmse_before: float
    rmse_after: float
    mae_before: float
    mae_after: float
    ssr: float
    converged: bool
    optimizer_result: OptimizeResult
    time: np.ndarray = field(repr=False)
    initial_state: float = field(repr=False)


@dataclass
class DatasetArrays:
    """Preprocessed arrays extracted from the measurement CSV."""

    time: np.ndarray
    y_observed: np.ndarray
    control_matrix: np.ndarray
    disturbance_matrix: np.ndarray
    initial_state: float


def load_long_period_csv(data_path: str | Path) -> pd.DataFrame:
    """Load and preprocess the long-period greenhouse dataset."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")

    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns from {path.name}")

    time = df.iloc[:, 0].astype(float).values
    order = np.argsort(time)
    df = df.iloc[order].reset_index(drop=True)
    time = df.iloc[:, 0].astype(float).values

    _, unique_idx = np.unique(time, return_index=True)
    if len(unique_idx) != len(time):
        df = df.iloc[unique_idx].reset_index(drop=True)

    return df


def build_dataset_arrays(df: pd.DataFrame) -> DatasetArrays:
    """Extract control, disturbance, and observation arrays from a dataframe."""
    time = df.iloc[:, 0].astype(float).values
    indoor_measured = df.iloc[:, 9].astype(float).values
    env_in = df.iloc[:, 9:22].astype(float).values
    env_out = df.iloc[:, 1:22].astype(float).values

    control = np.column_stack((time, env_in))
    disturbance = np.column_stack((time, env_out))

    return DatasetArrays(
        time=time,
        y_observed=indoor_measured.astype(float),
        control_matrix=control,
        disturbance_matrix=disturbance,
        initial_state=float(indoor_measured[0]),
    )


def make_env_interpolators(
    control: np.ndarray,
    disturbance: np.ndarray,
) -> Tuple[Callable, Callable]:
    """Create linear interpolators for control and disturbance trajectories."""
    u_time, u_data = control[:, 0], control[:, 1:]
    d_time, d_data = disturbance[:, 0], disturbance[:, 1:]

    interp_u = interp1d(
        u_time, u_data, kind="linear", axis=0,
        bounds_error=False, fill_value=(u_data[0], u_data[-1]),
    )
    interp_d = interp1d(
        d_time, d_data, kind="linear", axis=0,
        bounds_error=False, fill_value=(d_data[0], d_data[-1]),
    )
    return interp_u, interp_d


def greenhouse_ode(
    t: float,
    x: np.ndarray,
    u_interp: Callable,
    d_interp: Callable,
    params: np.ndarray,
) -> np.ndarray:
    """
    Greenhouse indoor temperature ODE with inline calibration gains.

    Parameters
    ----------
    params : ndarray, shape (9,)
        [fan_efficiency_gain, k_par_sun, k_mech_air, k_nir_sun,
         k_ventilation, k_latent,
         inner_screen_transmittance, outer_screen_transmittance,
         cover_nir_transmittance]
    """
    (
        fan_efficiency_gain,
        k_par_sun,
        k_mech_air,
        k_nir_sun,
        k_ventilation,
        k_latent,
        inner_screen_transmittance,
        outer_screen_transmittance,
        cover_nir_transmittance,
    ) = params

    p = {
        "fan_efficiency_gain": fan_efficiency_gain,
        "k_par_sun": k_par_sun,
        "k_mech_air": k_mech_air,
        "k_nir_sun": k_nir_sun,
        "k_ventilation": k_ventilation,
        "k_latent": k_latent,
        "pad_air_coeff": PAD_AIR_COEFF,
        "air_density": 1.2,
        "air_height": 7.0,
        "floor_area": 32 * 28,
        "cover_area": 16 * 28 * 2 * np.sqrt(1.2**2 + 2**2),
        "sunlit_area_ratio": (16 * 28 * 2 * np.sqrt(1.2**2 + 2**2)) / (32 * 28) * 0.3065732500541557,
        "glob_air_absorption": 0.15,
        "cover_par_transmittance": 0.8425909928204053,
        "outer_screen_transmittance": outer_screen_transmittance,
        "inner_screen_transmittance": inner_screen_transmittance,
        "canopy_par_absorption": 0.4769119524092148,
        "cover_nir_transmittance": cover_nir_transmittance,
        "nir_screen_transmittance_1": 0.2,
        "nir_screen_transmittance_2": 0.3,
        "canopy_nir_reflectance": 0.3,
        "pressure": 101325.0,
        "specific_heat": 1005.0,
        "discharge_side": 0.65,
        "gravity": 9.8,
        "roof_area": 2 * 1 * (8 * 6 * 2 + 6) / 10.0 * 0.5241821765122272,
        "roof_height": 6.75,
        "latent_heat": 2.5e6,
        "fan_flow_rate": 8000 / 3600,
        "canopy_air_exchange": 2.5625848872192813e-9,
        "leaf_area_index": 0.6,
        "floor_par_reflectance": 0.2,
        "canopy_par_reflectance": 0.15,
        "par_extinction_upper": 0.5,
        "par_extinction_lower": 0.6,
        "floor_par_reflectance_diffuse": 0.699139536070679,
        "side_vent_area": 32.0 * 1.8 * 0.4907650212000715,
        "side_vent_height": 1.1,
    }

    env_out = d_interp(t).flatten()
    env_in = u_interp(t).flatten()

    t_in = float(x[0])
    t_in_safe = max(t_in, 1e-6)
    t_out = float(env_out[0]) if len(env_out) > 0 else 20.0
    rh_out = float(env_out[1]) / 100.0 if len(env_out) > 1 else 0.6
    i_glob = float(env_out[6]) if len(env_out) > 6 else 500.0
    rh_in = float(env_in[1]) / 100.0 if len(env_in) > 1 else 0.7

    actions = env_in[5:10] if len(env_in) > 9 else np.zeros(5, dtype=float)
    actions = np.pad(actions, (0, max(0, 5 - len(actions))), constant_values=0.0)
    u1, u2, u3, u4, u5 = actions

    # Fan efficiency (discrete speed levels)
    fan_efficiency = actions[0]
    if u1 == 1:
        fan_efficiency = 5.166692879294297
    elif u1 == 2:
        fan_efficiency = 6.062774403743111
    fan_efficiency *= p["fan_efficiency_gain"]

    # Cover and screen PAR transmittance
    tao_cov_par = (
        p["cover_par_transmittance"] * (1.0 - u3) * (1.0 - u4)
        + p["cover_par_transmittance"] * p["outer_screen_transmittance"] * u4 * (1.0 - u3)
        + p["cover_par_transmittance"] * p["inner_screen_transmittance"] * u3 * (1.0 - u4)
        + p["cover_par_transmittance"]
        * p["outer_screen_transmittance"]
        * p["inner_screen_transmittance"]
        * u3
        * u4
    )
    tao_screen_nir = (
        (1.0 - u3) * (1.0 - u4)
        + p["nir_screen_transmittance_1"] * u4 * (1.0 - u3)
        + p["nir_screen_transmittance_2"] * u3 * (1.0 - u4)
        + p["nir_screen_transmittance_1"] * p["nir_screen_transmittance_2"] * u3 * u4
    )

    # Natural ventilation
    f_vent_side = p["discharge_side"] * p["side_vent_area"] * np.sqrt(
        2.0 * p["gravity"] * p["side_vent_height"] * abs(t_out - t_in) / t_in_safe
    )
    f_vent_roof = -p["discharge_side"] * p["roof_area"] * np.sqrt(
        2.0 * p["gravity"] * p["roof_height"] * abs(t_out - t_in) / t_in_safe
    )
    f_vent = (f_vent_side + f_vent_roof) / p["floor_area"]

    # Pad and fog system
    p_sat_out = 10.0 ** (7.5 * t_out / (t_out + 273.15)) * 100.0
    p_sat_in = 10.0 ** (7.5 * t_in / (t_in + 273.15)) * 100.0
    x_pad = (
        0.0
        if (p["pressure"] - rh_out * p_sat_out * t_out) == 0
        else 0.622 * (rh_out * p_sat_out * t_out) / (p["pressure"] - rh_out * p_sat_out * t_out)
    )
    x_out_val = 0.048508341791319  # calibrated constant (legacy value)

    q_pad = p["fan_flow_rate"] * fan_efficiency
    f_pad = q_pad / p["floor_area"]

    vp_can = 611.21 * np.exp(17.502 * t_in / (t_in + 240.97))
    p_sat_air = 610.78 * np.exp(17.2694 * t_in / (t_in + 238.3))
    vp_air = rh_in * p_sat_air
    p_sat_air_out = 610.78 * np.exp(17.2694 * t_out / (t_out + 238.3))
    vp_out = rh_out * p_sat_air_out

    t_wet = t_out - (1.0 - rh_out) * (0.0005 * t_out**2 + 0.15 * t_out + 1.6)
    pad_denom = t_out - t_wet
    pad_efficiency = 0.0 if pad_denom == 0 else (t_out - t_in) / pad_denom

    mv_can_air = p["canopy_air_exchange"] * (vp_can - vp_air)

    # Radiation balance
    r_par_gh = (1.0 - p["glob_air_absorption"]) * tao_cov_par * i_glob * p["canopy_par_absorption"]
    r_par_sun = p["sunlit_area_ratio"] * i_glob * tao_cov_par
    r_par_flr_can = (
        r_par_gh
        * np.exp(-p["par_extinction_upper"] * p["leaf_area_index"])
        * p["floor_par_reflectance"]
        * (1.0 - p["canopy_par_reflectance"])
        * (1.0 - np.exp(-p["par_extinction_lower"] * p["leaf_area_index"]))
    )
    r_floor_sun = r_par_gh * p["floor_par_reflectance_diffuse"]

    r_par_sun_can = p["k_par_sun"] * (r_par_sun + r_par_flr_can - r_floor_sun)
    r_nir_sun_can = (
        p["k_nir_sun"] * i_glob * p["cover_nir_transmittance"] * tao_screen_nir * (1.0 - p["canopy_nir_reflectance"])
    )

    h_vent = (
        p["k_ventilation"]
        * p["air_density"]
        * p["specific_heat"]
        * f_vent
        * (t_out - t_in)
        * (1.0 - u1)
        * (2.0 - u1)
        / 2.0
    )
    h_pad_air = (
        p["pad_air_coeff"]
        * f_pad
        * (p["air_density"] * p["specific_heat"] * t_out - 2.45e6 * p["air_density"] * (pad_efficiency * (x_pad - x_out_val)))
        * (1.0 - u2)
    )
    h_mech_air = p["k_mech_air"] * f_pad * p["air_density"] * p["specific_heat"] * t_in * u2
    l_can_air = p["k_latent"] * mv_can_air * p["latent_heat"]

    q_net = r_par_sun_can - r_nir_sun_can + h_vent - h_pad_air - h_mech_air - l_can_air
    d_t_dt = q_net / (p["air_density"] * p["specific_heat"] * p["air_height"])
    return np.array([float(d_t_dt)], dtype=float)


def simulate_temperature(
    params: np.ndarray,
    dataset: DatasetArrays,
    u_interp: Callable,
    d_interp: Callable,
) -> Tuple[Optional[np.ndarray], bool]:
    """Integrate the greenhouse ODE over the dataset time horizon."""
    sol = solve_ivp(
        fun=lambda t, x: greenhouse_ode(t, x, u_interp, d_interp, params),
        t_span=(float(dataset.time.min()), float(dataset.time.max())),
        y0=np.array([dataset.initial_state], dtype=float),
        t_eval=dataset.time.astype(float),
        method="RK45",
        rtol=5e-6,
        atol=1e-8,
        max_step=600.0,
    )
    if not sol.success or sol.y.shape[1] != dataset.time.size:
        return None, False
    return sol.y.flatten(), True


def _residual_vector(
    params: np.ndarray,
    dataset: DatasetArrays,
    u_interp: Callable,
    d_interp: Callable,
) -> np.ndarray:
    y_pred, ok = simulate_temperature(params, dataset, u_interp, d_interp)
    if not ok:
        return np.ones_like(dataset.y_observed, dtype=float) * 1e6
    residual = (y_pred - dataset.y_observed).astype(float)
    residual[~np.isfinite(residual)] = 1e6
    return residual


def compute_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """Return RMSE and MAE (°C)."""
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))
    return rmse, mae


def run_parameter_estimation(
    data_path: str | Path = "data/LongPeriod.csv",
    params_initial: Optional[np.ndarray] = None,
    bounds: Tuple[np.ndarray, np.ndarray] = (-5.0 * np.ones(9), 5.0 * np.ones(9)),
    verbose: bool = True,
) -> EstimationResult:
    """
    Run least-squares parameter estimation on long-period greenhouse data.

    Parameters
    ----------
    data_path : str or Path
        Path to the CSV measurement file.
    params_initial : ndarray, optional
        Initial parameter vector (length 9). Defaults to calibrated values.
    bounds : tuple of ndarray
        Lower and upper bounds for each parameter.
    verbose : bool
        Print a summary report when True.

    Returns
    -------
    EstimationResult
    """
    df = load_long_period_csv(data_path)
    dataset = build_dataset_arrays(df)
    u_interp, d_interp = make_env_interpolators(dataset.control_matrix, dataset.disturbance_matrix)

    p0 = DEFAULT_PARAMS.copy() if params_initial is None else np.asarray(params_initial, dtype=float)

    if verbose:
        print("Starting least-squares parameter estimation...")

    opt_result = least_squares(
        fun=_residual_vector,
        x0=p0,
        args=(dataset, u_interp, d_interp),
        bounds=bounds,
        method="trf",
        jac="cs",
        tr_solver="exact",
        x_scale="jac",
        loss="linear",
        ftol=1e-12,
        gtol=1e-12,
        xtol=1e-12,
        max_nfev=2000,
        verbose=0,
    )

    y_before, ok_b = simulate_temperature(p0, dataset, u_interp, d_interp)
    y_after, ok_a = simulate_temperature(opt_result.x, dataset, u_interp, d_interp)

    rmse_b, mae_b = compute_metrics(y_before, dataset.y_observed) if ok_b else (np.nan, np.nan)
    rmse_a, mae_a = compute_metrics(y_after, dataset.y_observed) if ok_a else (np.nan, np.nan)

    result = EstimationResult(
        params_initial=p0,
        params_estimated=opt_result.x,
        y_observed=dataset.y_observed,
        y_predicted_before=y_before if ok_b else np.array([]),
        y_predicted_after=y_after if ok_a else np.array([]),
        rmse_before=rmse_b,
        rmse_after=rmse_a,
        mae_before=mae_b,
        mae_after=mae_a,
        ssr=float(np.sum(opt_result.fun**2)),
        converged=bool(opt_result.success),
        optimizer_result=opt_result,
        time=dataset.time,
        initial_state=dataset.initial_state,
    )

    if verbose:
        print_estimation_report(result)

    return result


def print_estimation_report(result: EstimationResult) -> None:
    """Print a formatted summary of the estimation results."""
    print("\n" + "=" * 60)
    print("Least-Squares Parameter Estimation Results")
    print("=" * 60)
    print(f"Initial parameters: {np.array2string(result.params_initial, precision=8, separator=', ')}")
    print(f"Estimated parameters: {np.array2string(result.params_estimated, precision=8, separator=', ')}")
    print("-" * 60)
    print(f"RMSE before: {result.rmse_before:.4f} °C | MAE before: {result.mae_before:.4f} °C")
    print(f"RMSE after:  {result.rmse_after:.4f} °C | MAE after:  {result.mae_after:.4f} °C")
    print(f"SSR after optimization: {result.ssr:.4f}")
    print(f"Converged: {'yes' if result.converged else 'no'}")
    print("=" * 60)

