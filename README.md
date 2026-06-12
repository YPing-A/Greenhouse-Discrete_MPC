# Greenhouse MPC — Strawberry Growth Requirements

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-14%20passed-brightgreen.svg)](#run-tests)

**Simulation and Experimental Validation of Discrete Model Predictive Control for Greenhouse Climate Based on Strawberry Growth Requirements**

Open-source companion code for the paper above: greenhouse physics model, strawberry crop model, multiple MPC strategies, parameter estimation, and full experiment reproduction materials.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Overview](#api-overview)
- [Reproducing Paper Experiments](#reproducing-paper-experiments)
- [Data Format](#data-format)
- [Calibration Parameters](#calibration-parameters)
- [Known Issues](#known-issues)
- [Citation](#citation)
- [License](#license)

---

## Overview

This project implements **discrete model predictive control (MPC) for greenhouse climate management driven by strawberry growth requirements**:

1. **Greenhouse ODE model** — first-principles indoor temperature dynamics (radiation, ventilation, pad cooling, evapotranspiration).
2. **Strawberry growth model** — LUE + GDD with temperature-stress effects on yield partitioning.
3. **MPC controllers** — Continuous, On-Off, PS-MPC, and PWM signal mapping.
4. **Target scheduling** — five growth stages × six daily time blocks.
5. **Parameter estimation** — least-squares fitting against long-period measured data.
6. **Paper notebooks** — full figure and table reproduction.

### Study Setup

| Item | Value |
|------|-------|
| Greenhouse | Venlo-type, ~32 m × 28 m |
| Crop | Strawberry (*Fragaria × ananassa*) |
| Control vector `u` | `[u1, u2, u3, u4, u5]` |
| `u1` | Fan speed [0, 2] |
| `u2` | Pad / fog [0, 1] |
| `u3` | Inner shading [0, 1] |
| `u4` | Outer shading [0, 1] |
| `u5` | Roof vent [0, 1] |

---

## Architecture

The codebase is organized in two layers:

```
┌─────────────────────────────────────────────────────────────┐
│  greenhouse_mpc/          Installable Python package        │
│  (recommended for new work)                                 │
│  • GreenhouseModel, StrawberryGrowthSimulator               │
│  • ContinuousMPC / OnOffMPC / PSMPC / PWMController         │
│  • Target schedule, visualization, growth coupling          │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│  model/GreenhouseModel/   Parameter estimation modules      │
│  • greenhouse_parameter_estimation.py                       │
│  • plotting.py                                              │
│  • LongPeriodParameterEstimationEnd.ipynb (thin wrapper)    │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│  *\_mpc/ notebooks         Paper figure reproduction          │
│  (inline code; legacy, being unified with package)            │
└─────────────────────────────────────────────────────────────┘
```

---

## Features

| Module | Location | Description |
|--------|----------|-------------|
| Greenhouse physics model | `greenhouse_mpc.models.GreenhouseModel` | Energy-balance ODE with inline calibration gains |
| Strawberry growth model | `greenhouse_mpc.models.StrawberryGrowthSimulator` | LUE + GDD + temperature stress |
| Continuous MPC | `greenhouse_mpc.controllers.ContinuousMPC` | SLSQP receding-horizon optimization |
| On-Off MPC | `greenhouse_mpc.controllers.OnOffMPC` | 16 discrete strategy enumeration |
| PS-MPC | `greenhouse_mpc.controllers.PSMPC` | Multi-horizon strategy selection |
| PWM control | `greenhouse_mpc.controllers.PWMController` | Continuous → PWM actuator signals |
| Target schedule | `greenhouse_mpc.utils.target_schedule` | Stage/day temperature bands |
| Growth coupling | `greenhouse_mpc.utils.GrowthIntegrationRunner` | MPC temperature → strawberry yield |
| Parameter estimation | `model/GreenhouseModel/greenhouse_parameter_estimation.py` | 9-parameter least-squares fitting |
| Publication plots | `model/GreenhouseModel/plotting.py` | Journal-style validation figures |

---

## Repository Structure

```
paper-MPC/
├── greenhouse_mpc/                    # ★ Installable package (start here)
│   ├── greenhouse_mpc/
│   │   ├── models/
│   │   │   ├── greenhouse_model.py
│   │   │   └── strawberry_model.py
│   │   ├── controllers/
│   │   │   ├── continuous_mpc.py
│   │   │   ├── onoff_mpc.py
│   │   │   ├── ps_mpc.py
│   │   │   └── pwm.py
│   │   └── utils/
│   │       ├── target_schedule.py
│   │       ├── visualization.py
│   │       └── growth_integration.py
│   ├── examples/                      # 01–05 runnable scripts
│   ├── tests/                         # 14 unit tests
│   └── README.md
│
├── model/
│   ├── GreenhouseModel/
│   │   ├── greenhouse_parameter_estimation.py
│   │   ├── plotting.py
│   │   ├── LongPeriodParameterEstimationEnd.ipynb
│   │   ├── data/LongPeriod.csv
│   │   ├── correlation/
│   │   └── data_filtering/
│   └── StraberryModel/                # Legacy strawberry notebook
│
├── temperature_only_mpc/              # Paper: temperature-only MPC
├── light_temperature_mpc/             # Paper: light–temperature MPC
├── target_selection_mpc/              # Paper: objective-function comparison
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

**Requirements:** Python ≥ 3.10, NumPy, Pandas, SciPy, Matplotlib, tqdm, openpyxl

```bash
# Recommended: install the package in editable mode
cd greenhouse_mpc
pip install -e .

# Or install root-level dependencies only
pip install -r requirements.txt
```

### Run Tests

```bash
cd greenhouse_mpc
python -m pytest tests/ -v
```

14 unit tests cover models, all three MPC variants, PWM encoding, target scheduling, growth integration, and legacy parameter aliases.

---

## Quick Start

### 1. Continuous MPC

```python
from greenhouse_mpc.models import GreenhouseModel
from greenhouse_mpc.controllers import ContinuousMPC
from greenhouse_mpc.utils import plot_mpc_results
from greenhouse_mpc.utils.target_schedule import target_schedule

env = GreenhouseModel()                                    # synthetic weather if no CSV
mpc = ContinuousMPC(target_fn=target_schedule)
result = mpc.run(env)
plot_mpc_results(env, result)
```

```bash
cd greenhouse_mpc
python examples/01_basic_continuous_mpc.py
python examples/02_compare_strategies.py      # compare Continuous / On-Off / PS-MPC
python examples/04_mpc_with_strawberry.py     # MPC → strawberry yield coupling
```

### 2. Measured Weather Data

```python
env = GreenhouseModel(
    data_path="target_selection_mpc/data/室外环境条件20230910-20240201.csv"
)
```

### 3. Strawberry Growth Simulation

```python
from greenhouse_mpc.models import StrawberryGrowthSimulator

sim = StrawberryGrowthSimulator({"sim_days": 144})
sim.generate_env_data(seed=42)
sim.run_simulation()
sim.print_key_stats()
```

### 4. Parameter Estimation

```bash
cd model/GreenhouseModel
python -c "from greenhouse_parameter_estimation import run_parameter_estimation; run_parameter_estimation('data/LongPeriod.csv')"
```

Or open and run `LongPeriodParameterEstimationEnd.ipynb` (calls the same module).

```python
from greenhouse_parameter_estimation import run_parameter_estimation
from plotting import plot_temperature_validation

result = run_parameter_estimation("data/LongPeriod.csv")
# result.rmse_after ≈ 1.41 °C on LongPeriod.csv (10 811 samples)

plot_temperature_validation(
    time_sec=result.time,
    y_measured=result.y_observed,
    y_simulated=result.y_predicted_after,
    mae=result.mae_after,
)
```

---

## API Overview

### `GreenhouseModel`

```python
env = GreenhouseModel(
    data_path="path/to/weather.csv",   # optional
    params={"k_par_sun": 0.70},         # override calibration gains
)
x_next = env.step(x=25.0, t_current=0.0, u=[0, 0, 0, 0, 0])
```

### MPC Controllers

```python
from greenhouse_mpc.controllers import ContinuousMPC, OnOffMPC, PSMPC

for Controller in [ContinuousMPC, OnOffMPC, PSMPC]:
    result = Controller(target_fn=target_schedule).run(env)
    # result keys: time_ctrl, x_traj, u_traj, target_low, target_high, ...
```

### Growth Integration

```python
from greenhouse_mpc.utils.growth_integration import GrowthIntegrationRunner

runner = GrowthIntegrationRunner(env, StrawberryGrowthSimulator({"sim_days": 140}))
mpc_result = runner.run_continuous_mpc(target_fn=target_schedule)
growth_df = runner.run_strawberry()
```

---

## Reproducing Paper Experiments

| Experiment | Entry Point | Notes |
|------------|-------------|-------|
| Parameter estimation | `model/GreenhouseModel/LongPeriodParameterEstimationEnd.ipynb` | Uses `greenhouse_parameter_estimation.py` |
| T–RH correlation | `model/GreenhouseModel/correlation/correlation.ipynb` | |
| Data filtering | `model/GreenhouseModel/data_filtering/data_filtering.ipynb` | |
| Strawberry growth | `model/StraberryModel/StraberryModel.ipynb` | Legacy notebook |
| Continuous MPC | `temperature_only_mpc/MPC/MPC-Greenhouse11End.ipynb` | |
| On-Off MPC | `temperature_only_mpc/TS-MPC/NewEnv-MCP-onoff.ipynb` | |
| PS-MPC | `temperature_only_mpc/PS-MPC/PS-MPC.ipynb` | |
| PWM-MPC | `temperature_only_mpc/PWM-MPC/PWM-MPC-rangee.ipynb` | |
| Light–temperature MPC | `light_temperature_mpc/` notebooks | |
| Objective comparison | `target_selection_mpc/MPC-Greenhouse11-*.ipynb` | T / ET / LET / Cure |

**Steps:**

1. `pip install -e greenhouse_mpc` and `pip install -r requirements.txt`
2. Confirm each notebook's `data_path` is correct
3. Run notebooks top-to-bottom in Jupyter
4. Outputs are saved in `result/` subdirectories or alongside notebooks

---

## Data Format

### Weather CSV (MPC input)

| Column | Description | Unit |
|--------|-------------|------|
| `time` / `realtime` | Timestamp | s or datetime |
| `airtem` | Outdoor temperature | °C |
| `airhum` | Outdoor relative humidity | % |
| `solarall` / `solarpar` | Solar radiation | W/m² |

**Key files:**

- `target_selection_mpc/data/室外环境条件20230910-20240201.csv`
- `target_selection_mpc/data/室外环境条件20240910-20250201.csv`
- `model/GreenhouseModel/data/LongPeriod.csv` — parameter estimation (indoor/outdoor T–RH + control states)

### Target Schedule

Defined in `greenhouse_mpc/greenhouse_mpc/utils/target_schedule.py`.

Format: `[T_low, T_high, T_hard_low, T_hard_high, T_cap_high]` (°C)

---

## Calibration Parameters

Nine parameters are estimated via least squares; one pad coefficient is fixed.
Calibration gains are applied **inline** in the ODE (not as post-hoc multipliers).

| Canonical name | Legacy alias | Physical meaning |
|----------------|--------------|------------------|
| `fan_efficiency_gain` | `yit_fan_rate` | Fan ventilation efficiency scale |
| `k_par_sun` | `params2` | PAR radiation gain on canopy |
| `k_mech_air` | `params3` | Mechanical (pad) air heating gain |
| `k_nir_sun` | `params4` | NIR solar radiation gain |
| `k_ventilation` | `params5` | Natural ventilation heat exchange |
| `k_latent` | `params6` | Latent heat (evapotranspiration) |
| `inner_screen_transmittance` | `tao_covin` | Inner screen PAR transmittance |
| `outer_screen_transmittance` | `tao_covout` | Outer screen PAR transmittance |
| `cover_nir_transmittance` | `tao_CovNIR` | Cover NIR transmittance |
| `pad_air_coeff` *(fixed)* | `H_padAir_coeff` | Pad air heat exchange coefficient |

Both naming schemes are accepted by `GreenhouseModel(params={...})`.

**Default calibrated values** (RMSE ≈ 1.41 °C on `LongPeriod.csv`):

```
[0.00544, 0.6864, 0.9871, 0.9092, 0.5397, 0.2852, 0.3562, 0.2656, 0.3997]
```

---

## Known Issues

| Issue | Status | Notes |
|-------|--------|-------|
| Notebook code duplication | Open | Most `*_mpc/` notebooks still embed inline `GreenhouseEnv` classes |
| Notebooks not using package | Open | Gradual migration to `import greenhouse_mpc` in progress |
| Indoor RH estimated | Open | `RH_in = RH_out − 5` in `GreenhouseModel` when not measured |
| ComplexWarning in ODE | Open | Rare under extreme conditions during parameter estimation |
| Legacy path / naming typos | Open | `Straberry`, `MCP` vs `MPC` in some filenames |
| Hard-coded notebook paths | Open | Check `data_path` if notebooks fail to load CSV |
| Citation placeholders | Open | Replace `TODO` in BibTeX before publication |
| No CI / env lock file | Open | No GitHub Actions or `environment.yml` yet |
| ~~Growth integration units~~ | **Fixed** | Solar radiation now integrated to MJ/m²/day |
| ~~Strawberry exp overflow~~ | **Fixed** | Exponent clipping in leaf growth function |
| ~~Parameter estimation inline code~~ | **Fixed** | Extracted to `greenhouse_parameter_estimation.py` |

---

## Citation

```bibtex
@article{greenhouse_mpc_strawberry_2025,
  title   = {Simulation and Experimental Validation of Discrete Model Predictive Control for Greenhouse Climate Based on Strawberry Growth Requirements},
  author  = {TODO: Author Names},
  journal = {TODO: Journal Name},
  year    = {2025},
  note    = {Code: https://github.com/TODO/your-repo}
}
```

---

## License

[MIT License](LICENSE)

---

## Contributing

Pull requests welcome for:

- Migrating notebooks to `greenhouse_mpc` imports
- CI/CD and automated notebook smoke tests
- Filling in citation metadata
- Bug fixes and numerical stability

For questions, open a GitHub Issue or contact the corresponding author.
