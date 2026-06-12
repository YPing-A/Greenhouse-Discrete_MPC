"""
Strawberry Crop Growth Simulator
=================================

Temperature-stress-modified crop growth model for strawberry
(Fragaria × ananassa) based on light use efficiency (LUE)
and growing degree days (GDD).

The model simulates:
1. Light interception (Beer-Lambert law)
2. Dry matter production (LUE approach, modified by temperature stress)
3. Dry matter partitioning (sink strength based on inflorescence growth)
4. Fruit fresh weight and yield

Temperature stress modifies the effective LUE and the fraction of
dry matter allocated to fruits (AFn).

References
----------
Based on a modified version of the LINTUL crop growth model adapted
for greenhouse strawberry production.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

DEFAULT_GROWTH_PARAMS = {
    # Simulation
    "sim_days": 144,
    # Canopy light interception
    "k": 0.7,  # light extinction coefficient [0.6–0.8]
    "LUE_default": 3.2,  # LUE without stress [g/MJ; 2.5–4.0]
    # Fruit quality
    "DMC": 0.12,  # dry matter content of fruit [0.08–0.15]
    "Pd": 10,  # planting density [plants/m²; 8–12]
    # Leaf and inflorescence
    "C": 220.0,  # cumulative GDD threshold for leaf growth (°C)
    "k_rfg": 0.045,  # inflorescence growth parameter
    "max_p": 10,  # maximum number of leaves per plant
    "max_q": 5,  # maximum number of inflorescences per plant
    "flowering_days": [35, 50, 65, 80, 95],
    # Temperature stress
    "t_low_stress": 5.0,  # low temperature stress threshold (°C)
    "t_high_stress": 32.0,  # high temperature stress threshold (°C)
    "lue_high_stress_coef": 0.05,  # LUE reduction per °C above t_high_stress
    "lue_low_stress_coef": 0.1,  # LUE reduction per °C below t_low_stress
    "afn_high_stress_coef": 0.95,  # AFn retention per °C above t_high_stress
    "T_base": 5.0,  # base temperature for GDD (°C)
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class StrawberryConfig:
    """Configuration for StrawberryGrowthSimulator.

    Parameters
    ----------
    params : dict, optional
        Override individual growth parameters.
    """

    params: Dict = field(default_factory=dict)

    def resolve(self) -> Dict:
        merged = dict(DEFAULT_GROWTH_PARAMS)
        merged.update(self.params)
        return merged


# ---------------------------------------------------------------------------
# Simulation result record
# ---------------------------------------------------------------------------


@dataclass
class DailyGrowthRecord:
    """Daily simulation output."""

    day: int
    sr: float
    t_avg: float
    t_max: float
    t_min: float
    lue_stress_coef: float
    afn_stress_coef: float
    lue_actual: float
    parn: float
    intercepted_light: float
    dm_gain: float
    dm_cumulative: float
    cumulative_gdd: float
    gs: float
    vs: float
    afn: float
    fruit_fresh_weight: float
    yield_per_area: float
    # Per-inflorescence data
    inflorescence_gdd: List[float]
    inflorescence_dry_weight: List[float]


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class StrawberryGrowthSimulator:
    """Temperature-stress-modified strawberry growth simulator.

    Simulates daily growth from transplanting through fruit production,
    accounting for temperature stress on both light use efficiency and
    dry matter partitioning.

    Parameters
    ----------
    config : StrawberryConfig or dict, optional
        Configuration object or dict of parameter overrides.

    Examples
    --------
    >>> sim = StrawberryGrowthSimulator({"sim_days": 140})
    >>> sim.generate_env_data(seed=42)
    >>> sim.run_simulation()
    >>> sim.print_key_stats()
    """

    def __init__(self, config=None):
        if config is None:
            self.params = dict(DEFAULT_GROWTH_PARAMS)
        elif isinstance(config, dict):
            merged = dict(DEFAULT_GROWTH_PARAMS)
            merged.update(config)
            self.params = merged
        elif isinstance(config, StrawberryConfig):
            self.params = config.resolve()
        else:
            raise TypeError(f"Expected dict or StrawberryConfig, got {type(config)}")

        self._validate_params()
        self.env_data: Dict[str, List[float]] = {}
        self.sim_result: pd.DataFrame = pd.DataFrame()
        self._daily_records: List[DailyGrowthRecord] = []

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_params(self) -> None:
        p = self.params
        if not (0.6 <= p["k"] <= 0.8):
            raise ValueError(f"Extinction coefficient k must be in [0.6, 0.8]; got {p['k']}")
        if not (2.5 <= p["LUE_default"] <= 4.0):
            raise ValueError(f"Default LUE must be in [2.5, 4.0]; got {p['LUE_default']}")
        if p["t_low_stress"] >= p["t_high_stress"]:
            raise ValueError(
                f"Low stress threshold ({p['t_low_stress']}) must be < high ({p['t_high_stress']})"
            )
        if not (0 < p["lue_high_stress_coef"] < 0.2):
            raise ValueError(f"LUE high stress coeff must be in (0, 0.2); got {p['lue_high_stress_coef']}")
        if p["sim_days"] < 30:
            raise ValueError(f"sim_days must be >= 30; got {p['sim_days']}")
        for day in p["flowering_days"]:
            if not (1 <= day <= p["sim_days"]):
                raise ValueError(f"Flowering day {day} out of range [1, {p['sim_days']}]")

    # ------------------------------------------------------------------
    # Environment data
    # ------------------------------------------------------------------

    def generate_env_data(
        self,
        seed: int = 42,
        sr_range: Tuple[float, float] = (12.0, 25.0),
        temp_range: Tuple[float, float] = (5.0, 22.0),
        temp_diff_range: Tuple[float, float] = (5.0, 10.0),
        lai_range: Tuple[float, float] = (0.5, 3.2),
    ) -> None:
        """Generate synthetic daily environmental data.

        Parameters
        ----------
        seed : int
            Random seed for reproducibility.
        sr_range : tuple of float
            Range for solar radiation (MJ/m²/day).
        temp_range : tuple of float
            Range for daily average temperature (°C).
        temp_diff_range : tuple of float
            Range for diurnal temperature variation (T_max - T_min, °C).
        lai_range : tuple of float
            Range for leaf area index (m²/m²).
        """
        rng = np.random.default_rng(seed)
        sim_days = self.params["sim_days"]
        days = np.arange(1, sim_days + 1)

        # Solar radiation
        sr_base = (sr_range[0] + sr_range[1]) / 2.0 + 3.0 * np.sin(
            days / sim_days * 2 * np.pi
        )
        sr_noise = rng.normal(0, 1.5, sim_days)
        Sr_list = [
            max(sr_range[0], min(round(sr_base[i] + sr_noise[i], 1), sr_range[1]))
            for i in range(sim_days)
        ]

        # Temperatures
        T_avg_list, T_max_list, T_min_list = [], [], []
        for _ in range(sim_days):
            t_avg = rng.uniform(*temp_range)
            t_diff = rng.uniform(*temp_diff_range)
            t_min = max(0.0, round(t_avg - t_diff / 2, 1))
            t_max = round(t_avg + t_diff / 2, 1)
            t_avg = round((t_min + t_max) / 2, 1)
            T_avg_list.append(t_avg)
            T_max_list.append(t_max)
            T_min_list.append(t_min)

        # LAI
        lai_base = lai_range[1] * (1 - np.exp(-(days - 1) / 30))
        lai_noise = rng.normal(0, 0.1, sim_days)
        LAI_list = [
            max(lai_range[0], min(round(lai_base[i] + lai_noise[i], 2), lai_range[1]))
            for i in range(sim_days)
        ]

        self.env_data = {
            "Sr_list": Sr_list,
            "T_avg_list": T_avg_list,
            "T_max_list": T_max_list,
            "T_min_list": T_min_list,
            "LAI_list": LAI_list,
        }

    def set_env_data(self, env_data: Dict[str, List[float]]) -> None:
        """Set environment data from external source (e.g., measurements).

        Required keys: Sr_list, T_max_list, T_min_list, T_avg_list, LAI_list.
        """
        required = {"Sr_list", "T_max_list", "T_min_list", "T_avg_list", "LAI_list"}
        missing = required - set(env_data.keys())
        if missing:
            raise ValueError(f"Missing required keys: {missing}")
        lengths = {k: len(env_data[k]) for k in required}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Inconsistent data lengths: {lengths}")
        self.params["sim_days"] = lengths.popitem()[1]
        self.env_data = env_data

    # ------------------------------------------------------------------
    # Core computation methods
    # ------------------------------------------------------------------

    def _calc_temp_stress_coef(self, T_max: float, T_min: float) -> Tuple[float, float]:
        """Compute temperature stress coefficients for LUE and AFn.

        Returns
        -------
        lue_coef : float
            Multiplier on LUE (1.0 = no stress, <1.0 = stress).
        afn_coef : float
            Multiplier on fruit allocation fraction (1.0 = no stress).
        """
        p = self.params
        lue_coef = 1.0
        afn_coef = 1.0

        if T_max > p["t_high_stress"]:
            excess = T_max - p["t_high_stress"]
            lue_coef = max(0.5, 1.0 - p["lue_high_stress_coef"] * excess)
            afn_coef = max(0.8, 1.0 - (1.0 - p["afn_high_stress_coef"]) * excess)

        if T_min < p["t_low_stress"]:
            deficit = p["t_low_stress"] - T_min
            lue_coef = max(0.4, lue_coef - p["lue_low_stress_coef"] * deficit)

        return round(lue_coef, 3), round(afn_coef, 3)

    def _calc_daily_gdd(self, T_min: float, T_max: float) -> float:
        """Calculate daily effective growing degree days."""
        p = self.params
        hours = np.arange(24)
        t_hour = T_min + (T_max - T_min) * np.sin(np.pi * (hours - 6) / 12)
        effective = np.maximum(0, t_hour - p["T_base"])
        return float(np.mean(effective[effective > 0])) if np.any(effective > 0) else 0.0

    def _calc_cumulative_gdd(self, day_idx: int, flower_day: Optional[int] = None) -> float:
        """Accumulate GDD from transplant or from flowering onset."""
        T_min_list = self.env_data["T_min_list"]
        T_max_list = self.env_data["T_max_list"]
        start = 0 if flower_day is None else (flower_day - 1)
        return sum(
            self._calc_daily_gdd(T_min_list[i], T_max_list[i])
            for i in range(start, day_idx + 1)
        )

    @staticmethod
    def _calc_parn(Sr: float) -> float:
        """Photosynthetically active radiation: PARn = Sr × 0.5."""
        return Sr * 0.5

    def _calc_intercepted_light(self, PARn: float, LAI: float) -> float:
        """Intercepted PAR: In = PARn × (1 - exp(-k·LAI))."""
        return PARn * (1.0 - np.exp(-self.params["k"] * LAI))

    def _calc_leaf_growth(self, cumulative_gdd: float, leaf_idx: int, prev_rlg: float) -> Tuple[float, float]:
        """Compute leaf relative growth and its increment."""
        C = self.params["C"]
        exponent = leaf_idx * (C - cumulative_gdd)
        # Clip exponent to avoid overflow in exp() for short-cycle / low-GDD runs.
        exponent = float(np.clip(exponent, -700.0, 700.0))
        rlg = 1.0 - 1.0 / (1.0 + np.exp(exponent))
        arlg = max(rlg - prev_rlg, 0.0)
        return rlg, arlg

    def _calc_inflorescence_growth(self, flower_gdd: float, prev_rfg: float) -> Tuple[float, float]:
        """Compute inflorescence relative growth and its increment."""
        k = self.params["k_rfg"]
        exponent = float(np.clip(-k * flower_gdd, -700.0, 700.0))
        rfg = 1.0 / (1.0 + 4019 * np.exp(exponent))
        arfg = 25.0 * max(rfg - prev_rfg, 0.0)
        return rfg, arfg

    @staticmethod
    def _calc_sink_strength(arfg_list: List[float]) -> Tuple[float, float]:
        """Compute generative and vegetative sink strength."""
        s = sum(arfg_list) + 1e-8
        return 0.24 * s, 13.0 * (0.07 * s)

    def _calc_dry_matter_distribution(
        self,
        admn: float,
        gs: float,
        vs: float,
        arfg_list: List[float],
        prev_df: List[float],
        afn_stress_coef: float,
    ) -> Tuple[float, List[float], List[float]]:
        """Compute dry matter partitioning among inflorescences."""
        s = sum(arfg_list) + 1e-8
        afn_base = gs / (vs + gs + 1e-8)
        afn = afn_base * afn_stress_coef

        dmf_list = [admn * afn * (arfg / s) for arfg in arfg_list]
        df_list = [p + dmf for p, dmf in zip(prev_df, dmf_list)]
        return round(afn, 3), dmf_list, df_list

    @staticmethod
    def _calc_fresh_weight(dry_weights: List[float], dmc: float, pd: float) -> Tuple[List[float], float, float]:
        """Convert dry weight to fresh weight and yield per area."""
        fw_list = [dw / dmc for dw in dry_weights]
        total_fw = sum(fw_list)
        yield_area = (total_fw * pd) / 1000.0
        return fw_list, round(total_fw, 2), round(yield_area, 3)

    # ------------------------------------------------------------------
    # Simulation runner
    # ------------------------------------------------------------------

    def run_simulation(self) -> pd.DataFrame:
        """Execute the full daily growth simulation.

        Returns
        -------
        pd.DataFrame
            Daily simulation results with columns for environmental
            conditions, stress coefficients, dry matter, and yield.

        Raises
        ------
        ValueError
            If environment data has not been set.
        """
        if not self.env_data:
            raise ValueError("Call generate_env_data() or set_env_data() first.")

        p = self.params
        ndays = p["sim_days"]
        max_p = p["max_p"]
        max_q = p["max_q"]
        flowering_days = p["flowering_days"] + [ndays + 1] * (
            max_q - len(p["flowering_days"])
        )

        # State
        tdm = 0.0
        rlg_prev = [0.0] * max_p
        rfg_prev = [0.0] * max_q
        df_prev = [0.0] * max_q

        records = []

        for idx in range(ndays):
            day = idx + 1
            Sr = self.env_data["Sr_list"][idx]
            T_max = self.env_data["T_max_list"][idx]
            T_min = self.env_data["T_min_list"][idx]
            LAI = self.env_data["LAI_list"][idx]

            # 1. Temperature stress
            lue_sc, afn_sc = self._calc_temp_stress_coef(T_max, T_min)
            lue_actual = p["LUE_default"] * lue_sc

            # 2. Light interception
            parn = self._calc_parn(Sr)
            i_light = self._calc_intercepted_light(parn, LAI)

            # 3. Dry matter production
            admn = i_light * lue_actual
            tdm += admn

            # 4. Growing degree days
            cum_gdd = self._calc_cumulative_gdd(idx)

            # 5. Leaf growth
            rlg_curr = []
            for li in range(1, max_p + 1):
                rlg, _ = self._calc_leaf_growth(cum_gdd, li, rlg_prev[li - 1])
                rlg_curr.append(rlg)
            rlg_prev = rlg_curr

            # 6. Inflorescence growth
            rfg_curr = []
            arfg_curr = []
            inflor_gdd = []
            for qi in range(max_q):
                fd = flowering_days[qi]
                fgdd = self._calc_cumulative_gdd(idx, fd) if day >= fd else 0.0
                rfg, arfg = self._calc_inflorescence_growth(fgdd, rfg_prev[qi])
                inflor_gdd.append(round(fgdd, 1))
                rfg_curr.append(rfg)
                arfg_curr.append(arfg)
            rfg_prev = rfg_curr

            # 7. Sink strength
            gs, vs = self._calc_sink_strength(arfg_curr)

            # 8. Dry matter partitioning
            afn, dmf_curr, df_curr = self._calc_dry_matter_distribution(
                admn, gs, vs, arfg_curr, df_prev, afn_sc
            )
            df_prev = df_curr

            # 9. Yield
            fw_list, total_fw, yield_per_area = self._calc_fresh_weight(
                df_curr, p["DMC"], p["Pd"]
            )

            # Build result dict
            res = {
                "day": day,
                "sr": round(Sr, 1),
                "t_max": T_max,
                "t_min": T_min,
                "t_avg": round((T_min + T_max) / 2, 1),
                "lue_stress_coef": lue_sc,
                "afn_stress_coef": afn_sc,
                "lue_actual": round(lue_actual, 2),
                "parn": round(parn, 2),
                "intercepted_light": round(i_light, 2),
                "dm_gain": round(admn, 2),
                "dm_cumulative": round(tdm, 2),
                "cumulative_gdd": round(cum_gdd, 1),
                "gs": round(gs, 3),
                "vs": round(vs, 3),
                "afn": afn,
                "fruit_fresh_weight": total_fw,
                "yield_kg_m2": yield_per_area,
            }
            for qi in range(max_q):
                res[f"inflor_{qi+1}_gdd"] = inflor_gdd[qi]
                res[f"inflor_{qi+1}_dm"] = round(df_curr[qi], 2)

            records.append(res)

        self.sim_result = pd.DataFrame(records)
        return self.sim_result

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def print_key_stats(self) -> None:
        """Print summary statistics from the simulation."""
        if self.sim_result.empty:
            raise ValueError("Run run_simulation() first.")

        df = self.sim_result
        ndays = self.params["sim_days"]
        t_high = self.params["t_high_stress"]
        t_low = self.params["t_low_stress"]

        first_yield = df[df["yield_kg_m2"] > 0.01]["day"].min()
        max_y = df["yield_kg_m2"].max()
        max_y_day = df.loc[df["yield_kg_m2"].idxmax(), "day"]
        final_y = df["yield_kg_m2"].iloc[-1]
        final_tdm = df["dm_cumulative"].iloc[-1]

        high_s = (df["t_max"] > t_high).sum()
        low_s = (df["t_min"] < t_low).sum()
        total_s = ((df["t_max"] > t_high) | (df["t_min"] < t_low)).sum()

        print("=" * 70)
        print(f"  Strawberry Growth Simulation Summary ({ndays} days)")
        print("=" * 70)
        print(f"  First fruit day:              day {first_yield}")
        print(f"  Max yield:                    {max_y:.3f} kg/m² (day {max_y_day})")
        print(f"  Final yield:                  {final_y:.3f} kg/m²")
        print(f"  Final cumulative DM:          {final_tdm:.1f} g/m²")
        print(f"  Heat stress days (T>{t_high}): {high_s} ({100*high_s/ndays:.1f}%)")
        print(f"  Cold stress days (T<{t_low}):  {low_s} ({100*low_s/ndays:.1f}%)")
        print(f"  Total stress days:            {total_s} ({100*total_s/ndays:.1f}%)")
        print(f"  Mean LUE stress coef:         {df['lue_stress_coef'].mean():.3f}")
        print(f"  Mean AFn stress coef:         {df['afn_stress_coef'].mean():.3f}")
        print("=" * 70)

    def save_result(self, path: str = "strawberry_simulation.xlsx") -> None:
        """Save simulation results to Excel."""
        if self.sim_result.empty:
            raise ValueError("Run run_simulation() first.")
        self.sim_result.to_excel(path, index=False, engine="openpyxl")
        print(f"Results saved to {path}")
