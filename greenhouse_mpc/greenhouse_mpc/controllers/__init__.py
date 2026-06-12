"""
greenhouse_mpc.controllers — Model Predictive Control implementations.

Available controllers
--------------------
ContinuousMPC
    Continuous-action MPC using scipy.optimize.minimize (SLSQP).
OnOffMPC
    Discrete on-off MPC using combinatorial enumeration over
    a pre-defined action table.
PWMController
    PWM signal generation from continuous control actions.
PSMPC
    Probability-based (strategy-selection) MPC using a control
    action group and rolling optimisation.
"""

from greenhouse_mpc.controllers.continuous_mpc import ContinuousMPC
from greenhouse_mpc.controllers.onoff_mpc import OnOffMPC
from greenhouse_mpc.controllers.pwm import PWMController, pwm_encode
from greenhouse_mpc.controllers.ps_mpc import PSMPC

__all__ = [
    "ContinuousMPC",
    "OnOffMPC",
    "PWMController",
    "pwm_encode",
    "PSMPC",
]
