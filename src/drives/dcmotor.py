"""Brushed DC motor: L di/dt = v - R i - Kt w,  J dw/dt = Kt i - B w - T_load.

design_dc_speed_pi tunes a single speed PI acting on armature voltage using the
dominant mechanical pole (armature inductance neglected in the design, kept in
the simulation).
"""
from dataclasses import dataclass
import numpy as np
from .foc import PIController


@dataclass
class DCMotorParams:
    R: float = 1.0
    L: float = 5e-3
    Kt: float = 0.1     # N m / A, also V s / rad
    J: float = 1e-3
    B: float = 1e-4
    V_max: float = 48.0

    def __post_init__(self):
        if not (self.R > 0 and self.L > 0 and self.Kt > 0 and self.J > 0
                and self.B >= 0 and self.V_max > 0):
            raise ValueError("R, L, Kt, J, V_max must be positive and B nonnegative")


class DCMotor:
    def __init__(self, params: DCMotorParams):
        self.P = params
        self.x = np.zeros(2)  # [i, w]

    def deriv(self, x, v, T_load):
        P = self.P
        i, w = x
        return np.array([(v - P.R * i - P.Kt * w) / P.L,
                         (P.Kt * i - P.B * w - T_load) / P.J])

    def step(self, v, T_load, dt):
        f = self.deriv
        x = self.x
        k1 = f(x, v, T_load); k2 = f(x + 0.5 * dt * k1, v, T_load)
        k3 = f(x + 0.5 * dt * k2, v, T_load); k4 = f(x + dt * k3, v, T_load)
        self.x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return self.x


def design_dc_speed_pi(P: DCMotorParams, bandwidth_hz, Ts):
    """Speed PI on the w/v plant, approximately (Kt/R) / (J s + B + Kt^2/R),
    with pole/zero cancellation."""
    ws = 2 * np.pi * bandwidth_hz
    Beq = P.B + P.Kt ** 2 / P.R
    K = P.Kt / P.R
    Kp = P.J * ws / K
    Ki = max(Beq * ws / K, Kp * ws / 4.0)  # zero no slower than ws/4
    return PIController(Kp, Ki, Ts, -P.V_max, P.V_max)
