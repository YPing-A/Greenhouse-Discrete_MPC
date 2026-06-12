# greenhouse-mpc

**Model Predictive Control for Greenhouse Climate Management with Strawberry Crop Simulation**

Installable Python package — part of the [paper-MPC](../README.md) repository.

---

## Install

```bash
pip install -e .
```

**Requirements:** Python ≥ 3.10 · NumPy · Pandas · SciPy · Matplotlib · tqdm · openpyxl

---

## Quick Start

```python
from greenhouse_mpc.models import GreenhouseModel
from greenhouse_mpc.controllers import ContinuousMPC, OnOffMPC, PSMPC
from greenhouse_mpc.utils import plot_mpc_results, plot_growth_with_mpc
from greenhouse_mpc.utils.target_schedule import target_schedule

env = GreenhouseModel()                              # synthetic weather fallback
result = ContinuousMPC(target_fn=target_schedule).run(env)
plot_mpc_results(env, result)
```

Compare all three MPC strategies:

```python
results = {
    "Continuous MPC": ContinuousMPC(target_fn=target_schedule).run(env),
    "On-Off MPC":     OnOffMPC(target_fn=target_schedule).run(env),
    "PS-MPC":         PSMPC(target_fn=target_schedule).run(env),
}
plot_growth_with_mpc(results, env)
```

---

## Package Layout

```
greenhouse_mpc/
├── models/
│   ├── greenhouse_model.py      # First-principles ODE + calibration gains
│   └── strawberry_model.py      # LUE / GDD crop growth with temp stress
├── controllers/
│   ├── continuous_mpc.py        # scipy.optimize SLSQP MPC
│   ├── onoff_mpc.py             # 16-strategy discrete MPC
│   ├── ps_mpc.py                # Multi-horizon strategy-selection MPC
│   └── pwm.py                   # PWM signal encoding
└── utils/
    ├── target_schedule.py       # 5-stage × 6-block temperature targets
    ├── visualization.py         # MPC and growth result plots
    └── growth_integration.py    # MPC temperature → strawberry yield
```

---

## Examples

| Script | Description |
|--------|-------------|
| `examples/01_basic_continuous_mpc.py` | Single continuous MPC run |
| `examples/02_compare_strategies.py` | Compare three MPC variants |
| `examples/03_strawberry_growth.py` | Standalone crop simulation |
| `examples/04_mpc_with_strawberry.py` | MPC + yield coupling |
| `examples/05_pwm_signal.py` | PWM actuator signal demo |

```bash
python examples/01_basic_continuous_mpc.py
```

---

## Models

### `GreenhouseModel`

Energy-balance indoor temperature ODE. Calibration gains are applied inline:

| Parameter | Meaning |
|-----------|---------|
| `fan_efficiency_gain` | Fan ventilation scale |
| `k_par_sun` | PAR canopy radiation |
| `k_mech_air` | Mechanical pad heating |
| `k_nir_sun` | NIR solar radiation |
| `k_ventilation` | Natural ventilation |
| `k_latent` | Evapotranspiration |
| `inner_screen_transmittance` | Inner screen PAR transmission |
| `outer_screen_transmittance` | Outer screen PAR transmission |
| `cover_nir_transmittance` | Cover NIR transmission |
| `pad_air_coeff` | Pad air heat exchange (fixed) |

Legacy names (`params2`, `tao_covin`, etc.) are still accepted.

```python
env = GreenhouseModel(
    data_path="weather.csv",
    params={"k_par_sun": 0.70},
)
```

### `StrawberryGrowthSimulator`

- Light use efficiency (LUE) dry-matter production
- Growing degree days (GDD) phenology
- Temperature stress on LUE and fruit allocation (AFn)
- Sink-strength dry-matter partitioning

---

## Controllers

| Class | Method | Best for |
|-------|--------|----------|
| `ContinuousMPC` | `scipy.optimize.minimize` (SLSQP) | Smooth actuator commands |
| `OnOffMPC` | Enumerate 16 discrete strategies | Hardware-friendly switching |
| `PSMPC` | Multi-horizon strategy selection | Lower compute, near-optimal |
| `PWMController` | Duty-cycle encoding | Discrete actuator interfaces |

All controllers accept `target_fn(time_seconds) → [T_low, T_high, T_hard_low, T_hard_hard, T_cap_high]`.

---

## Weather Data

CSV columns (case-insensitive):

| Column | Unit |
|--------|------|
| `time` / `realtime` | s or datetime |
| `airtem` | °C |
| `airhum` | % |
| `solarall` / `solarpar` | W/m² |

Synthetic weather is generated automatically when no file is provided.

---

## Tests

```bash
python -m pytest tests/ -v    # 14 tests
```

Covers model creation, ODE integration, all MPC variants, PWM, target schedule, growth coupling (units + alignment), legacy parameter aliases, and numerical edge cases.

---

## Related Modules

Parameter estimation (outside this package):

- `../model/GreenhouseModel/greenhouse_parameter_estimation.py`
- `../model/GreenhouseModel/plotting.py`
- `../model/GreenhouseModel/LongPeriodParameterEstimationEnd.ipynb`

---

## Citation

```bibtex
@article{greenhouse_mpc_strawberry_2025,
  title   = {Simulation and Experimental Validation of Discrete Model Predictive Control for Greenhouse Climate Based on Strawberry Growth Requirements},
  author  = {TODO: Author Names},
  journal = {TODO: Journal Name},
  year    = {2025}
}
```

## License

[MIT License](../LICENSE)
