"""
greenhouse_mpc — Model Predictive Control for Greenhouse Climate Management
===========================================================================

A modular Python package implementing multiple model predictive control
strategies for greenhouse temperature regulation, coupled with a strawberry
crop growth simulation model.

Subpackages
-----------
models
    Greenhouse physical ODE model and strawberry crop growth simulator.
controllers
    MPC variants: continuous optimization, discrete on-off, PWM-based,
    probability-based selection (PS-MPC), and target-schedule-based control.
utils
    Data loading, target scheduling, visualization, and PCM-to-control
    signal conversion utilities.

Examples
--------
>>> from greenhouse_mpc.models import GreenhouseModel
>>> from greenhouse_mpc.controllers import ContinuousMPC
>>> env = GreenhouseModel(data_path="data/weather.csv")
>>> ctrl = ContinuousMPC(horizon_steps=3)
>>> result = ctrl.run(env)
"""

__version__ = "0.1.0"
__author__ = "paper-MPC authors"

from greenhouse_mpc import models
from greenhouse_mpc import controllers
from greenhouse_mpc import utils
