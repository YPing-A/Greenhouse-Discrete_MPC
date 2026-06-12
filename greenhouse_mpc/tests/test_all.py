"""
Tests for the greenhouse-mpc package.
"""

import warnings

import numpy as np
import pandas as pd

from greenhouse_mpc.models import GreenhouseModel, StrawberryGrowthSimulator
from greenhouse_mpc.controllers import ContinuousMPC, OnOffMPC, PSMPC, pwm_encode
from greenhouse_mpc.utils.target_schedule import target_schedule
from greenhouse_mpc.utils.growth_integration import GrowthIntegrationRunner


def test_greenhouse_model_creation():
    env = GreenhouseModel()
    assert env.p is not None
    assert len(env.p) > 20
    assert env.time is not None
    assert env.disturb.shape[1] == 4


def test_greenhouse_ode():
    env = GreenhouseModel()
    dxdt = env.ode(0.0, np.array([25.0]), np.zeros(5), np.array([20.0, 60.0, 55.0, 500.0]))
    assert isinstance(dxdt, np.ndarray)
    assert dxdt.shape == (1,)


def test_greenhouse_step():
    env = GreenhouseModel()
    x_next = env.step(25.0, 0.0, np.zeros(5))
    assert isinstance(x_next, float)


def test_continuous_mpc_smoke():
    env = GreenhouseModel()
    # Use a small slice for speed
    env.df = env.df.iloc[:60].reset_index(drop=True)
    env.time = env.df["time"].values.astype(float)
    env.disturb = env.df[["T_out", "RH_out", "RH_in", "I_Glob"]].values.astype(float)

    mpc = ContinuousMPC(target_fn=target_schedule)
    result = mpc.run(env)

    assert "x_traj" in result
    assert "u_traj" in result
    assert len(result["x_traj"]) == len(result["time_ctrl"]) + 1
    assert result["u_traj"].shape[1] == 5


def test_onoff_mpc_smoke():
    env = GreenhouseModel()
    env.df = env.df.iloc[:60].reset_index(drop=True)
    env.time = env.df["time"].values.astype(float)
    env.disturb = env.df[["T_out", "RH_out", "RH_in", "I_Glob"]].values.astype(float)

    mpc = OnOffMPC(target_fn=target_schedule)
    result = mpc.run(env)

    assert "x_traj" in result
    assert "u_traj" in result
    assert result["u_traj"].shape[1] == 5


def test_ps_mpc_smoke():
    env = GreenhouseModel()
    env.df = env.df.iloc[:60].reset_index(drop=True)
    env.time = env.df["time"].values.astype(float)
    env.disturb = env.df[["T_out", "RH_out", "RH_in", "I_Glob"]].values.astype(float)

    mpc = PSMPC(target_fn=target_schedule)
    result = mpc.run(env)

    assert "x_traj" in result
    assert "u_traj" in result


def test_pwm_encode():
    u = np.array([1.0, 0.5, 0.3, 0.7, 0.0])
    duty, pwm, t = pwm_encode(u, pwm_freq=5.0, duration=1.0, fs=200)
    assert pwm.shape[1] == 5
    assert len(t) == pwm.shape[0]
    assert np.all(pwm >= 0)
    assert np.all(pwm <= 2)  # fan channel ×2


def test_strawberry_simulator():
    sim = StrawberryGrowthSimulator({"sim_days": 30, "flowering_days": [18]})
    sim.generate_env_data(seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        df = sim.run_simulation()
    assert len(df) == 30
    assert "yield_kg_m2" in df.columns
    assert "lue_stress_coef" in df.columns


def test_strawberry_params_validation():
    try:
        StrawberryGrowthSimulator({"k": 0.9})  # out of range
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_target_schedule():
    target = target_schedule(0.0)  # day 0, hour 0
    assert len(target) == 5
    assert target[1] > target[0]  # high > low

    target2 = target_schedule(3600 * 12)  # day 0, hour 12
    assert target2 != target  # different hour block


def test_growth_integration_solar_units():
    """Daily Sr must be integrated to MJ/m²/day, not raw W/m²."""
    env = GreenhouseModel()
    env.df = env.df.iloc[:288].reset_index(drop=True)  # ~1 day of 5-min data
    env.time = env.df["time"].values.astype(float)
    env.disturb = env.df[["T_out", "RH_out", "RH_in", "I_Glob"]].values.astype(float)

    strawberry = StrawberryGrowthSimulator({"sim_days": 30, "flowering_days": [18]})
    runner = GrowthIntegrationRunner(env, strawberry)

    result = OnOffMPC(target_fn=target_schedule).run(env)
    runner._integrate_temperature(result)

    sr = strawberry.env_data["Sr_list"][0]
    assert 0.0 <= sr <= 50.0  # realistic MJ/m²/day range
    assert sr != float(np.mean(env.disturb[:, 3]))  # must not be raw W/m² mean


def test_growth_integration_temperature_alignment():
    env = GreenhouseModel()
    env.df = env.df.iloc[:60].reset_index(drop=True)
    env.time = env.df["time"].values.astype(float)
    env.disturb = env.df[["T_out", "RH_out", "RH_in", "I_Glob"]].values.astype(float)

    strawberry = StrawberryGrowthSimulator({"sim_days": 30, "flowering_days": [18]})
    runner = GrowthIntegrationRunner(env, strawberry)
    result = OnOffMPC(target_fn=target_schedule).run(env)
    runner._integrate_temperature(result)

    realised = result["x_traj"][1 : len(result["time_ctrl"]) + 1]
    assert len(strawberry.env_data["T_max_list"]) >= 1
    assert strawberry.env_data["T_max_list"][0] == float(np.max(realised))


def test_legacy_parameter_aliases():
    """Older notebooks may still pass legacy parameter key names."""
    env = GreenhouseModel(params={"params2": 0.7, "tao_covin": 0.35})
    assert env.p["k_par_sun"] == 0.7
    assert env.p["inner_screen_transmittance"] == 0.35
    assert env.p["params2"] == 0.7  # legacy alias retained


def test_dangerous_temperature_handling():
    """The ODE should not crash on extreme temperatures."""
    env = GreenhouseModel()
    # Very high indoor temperature
    dxdt1 = env.ode(0.0, np.array([60.0]), np.zeros(5), np.array([20.0, 60.0, 55.0, 500.0]))
    assert np.isfinite(dxdt1[0])
    # Very low indoor temperature
    dxdt2 = env.ode(0.0, np.array([-10.0]), np.zeros(5), np.array([20.0, 60.0, 55.0, 500.0]))
    assert np.isfinite(dxdt2[0])


if __name__ == "__main__":
    test_greenhouse_model_creation()
    test_greenhouse_ode()
    test_greenhouse_step()
    test_continuous_mpc_smoke()
    test_onoff_mpc_smoke()
    test_ps_mpc_smoke()
    test_pwm_encode()
    test_strawberry_simulator()
    test_strawberry_params_validation()
    test_target_schedule()
    test_growth_integration_solar_units()
    test_growth_integration_temperature_alignment()
    test_dangerous_temperature_handling()
    print("All tests passed!")
