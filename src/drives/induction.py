"""Induction motor steady-state per-phase equivalent circuit.

Circuit: Rs + jXs in series with [ jXm || (Rr'/s + jXr') ].
Torque uses the Thevenin equivalent seen from the rotor branch:
    T = 3 Vth^2 (Rr/s) / ( ws [ (Rth + Rr/s)^2 + (Xth + Xr)^2 ] )
Breakdown slip and torque in closed form:
    s_max = Rr / sqrt(Rth^2 + (Xth + Xr)^2)
    T_max = 3 Vth^2 / (2 ws [ Rth + sqrt(Rth^2 + (Xth + Xr)^2) ])
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class InductionParams:
    V_phase: float = 230.0    # rms phase voltage [V]
    f: float = 50.0           # supply frequency [Hz]
    p: int = 2                # pole pairs
    Rs: float = 0.4
    Xs: float = 1.0
    Rr: float = 0.3           # rotor resistance referred to stator
    Xr: float = 1.2
    Xm: float = 30.0

    def __post_init__(self):
        if not (self.V_phase > 0 and self.f > 0 and self.Rs >= 0 and self.Rr > 0
                and self.Xs >= 0 and self.Xr >= 0 and self.Xm > 0):
            raise ValueError("electrical parameters must be positive")
        if not (isinstance(self.p, int) and self.p >= 1):
            raise ValueError("p must be a positive integer")


class InductionMotor:
    def __init__(self, params: InductionParams):
        self.P = params

    @property
    def w_sync(self):
        """Synchronous mechanical speed [rad/s]."""
        return 2 * np.pi * self.P.f / self.P.p

    def thevenin(self):
        P = self.P
        Zm = 1j * P.Xm
        Zs = P.Rs + 1j * P.Xs
        Vth = P.V_phase * Zm / (Zs + Zm)
        Zth = Zs * Zm / (Zs + Zm)
        return abs(Vth), Zth.real, Zth.imag

    def slip(self, wm):
        return (self.w_sync - wm) / self.w_sync

    def torque_at_slip(self, s):
        P = self.P
        Vth, Rth, Xth = self.thevenin()
        s = np.asarray(s, dtype=float)
        s_safe = np.where(np.abs(s) < 1e-9, 1e-9, s)
        return (3 * Vth ** 2 * (P.Rr / s_safe)
                / (self.w_sync * ((Rth + P.Rr / s_safe) ** 2 + (Xth + P.Xr) ** 2)))

    def torque_speed_curve(self, n=400):
        s = np.linspace(1.0, 0.001, n)
        wm = self.w_sync * (1 - s)
        return wm, self.torque_at_slip(s), s

    def breakdown(self):
        """Closed-form (s_max, T_max)."""
        P = self.P
        Vth, Rth, Xth = self.thevenin()
        X = Xth + P.Xr
        s_max = P.Rr / np.sqrt(Rth ** 2 + X ** 2)
        T_max = 3 * Vth ** 2 / (2 * self.w_sync * (Rth + np.sqrt(Rth ** 2 + X ** 2)))
        return s_max, T_max

    def stator_current(self, s):
        P = self.P
        s = float(s)
        s_safe = s if abs(s) >= 1e-9 else 1e-9
        Zr = P.Rr / s_safe + 1j * P.Xr
        Zpar = (1j * P.Xm * Zr) / (1j * P.Xm + Zr)
        return P.V_phase / (P.Rs + 1j * P.Xs + Zpar)
