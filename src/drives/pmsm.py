"""dq-frame PMSM model with mechanical dynamics.

Electrical (rotor reference frame, motor convention):
    v_d = R i_d + L_d di_d/dt - w_e L_q i_q
    v_q = R i_q + L_q di_q/dt + w_e (L_d i_d + psi_pm)
Torque (amplitude invariant transforms):
    T_e = 1.5 p [psi_pm i_q + (L_d - L_q) i_d i_q]
Mechanical:
    J dw_m/dt = T_e - T_load - B w_m,   w_e = p w_m
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class PMSMParams:
    R: float = 0.05        # stator resistance [ohm]
    Ld: float = 0.30e-3    # d-axis inductance [H]
    Lq: float = 0.60e-3    # q-axis inductance [H]
    psi_pm: float = 0.06   # PM flux linkage [Wb]
    p: int = 4             # pole pairs
    J: float = 0.01        # inertia [kg m^2]
    B: float = 1e-3        # viscous friction [N m s]
    I_max: float = 200.0   # current limit (peak phase) [A]
    V_dc: float = 400.0    # DC link [V]

    # Note on the defaults: they are representative of an EV traction IPM and
    # are invented, not measured from a specific machine. The characteristic
    # current psi_pm/Ld = 0.06/0.3e-3 = 200 A equals I_max by deliberate
    # choice. That is the optimal field-weakening design point where the
    # constant-power speed range is theoretically unbounded, which is why the
    # example power envelope keeps rising instead of rolling off. Machines
    # with psi_pm/Ld > I_max show the finite envelope; see data/motors/.

    def __post_init__(self):
        if not (self.R >= 0 and self.Ld > 0 and self.Lq > 0 and self.psi_pm >= 0):
            raise ValueError("R must be nonnegative, Ld, Lq positive, psi_pm nonnegative")
        if not (isinstance(self.p, int) and self.p >= 1):
            raise ValueError("p must be a positive integer")
        if not (self.J > 0 and self.B >= 0 and self.I_max > 0 and self.V_dc > 0):
            raise ValueError("J, I_max, V_dc must be positive and B nonnegative")


def torque(P: PMSMParams, id_, iq):
    """Electromagnetic torque incl. reluctance term."""
    return 1.5 * P.p * (P.psi_pm * iq + (P.Ld - P.Lq) * id_ * iq)


class PMSM:
    """State x = [i_d, i_q, w_m, theta_m]."""

    def __init__(self, params: PMSMParams):
        self.P = params
        self.x = np.zeros(4)

    def derivatives(self, x, vd, vq, T_load):
        P = self.P
        id_, iq, wm, _ = x
        we = P.p * wm
        did = (vd - P.R * id_ + we * P.Lq * iq) / P.Ld
        diq = (vq - P.R * iq - we * (P.Ld * id_ + P.psi_pm)) / P.Lq
        Te = torque(P, id_, iq)
        dwm = (Te - T_load - P.B * wm) / P.J
        return np.array([did, diq, dwm, wm])

    def step(self, vd, vq, T_load, dt):
        """RK4 step, holding vd, vq, T_load constant over dt."""
        f = self.derivatives
        x = self.x
        k1 = f(x, vd, vq, T_load)
        k2 = f(x + 0.5 * dt * k1, vd, vq, T_load)
        k3 = f(x + 0.5 * dt * k2, vd, vq, T_load)
        k4 = f(x + dt * k3, vd, vq, T_load)
        self.x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return self.x

    @property
    def id(self): return self.x[0]
    @property
    def iq(self): return self.x[1]
    @property
    def wm(self): return self.x[2]
    @property
    def theta_e(self): return self.P.p * self.x[3]
    @property
    def torque(self): return torque(self.P, self.x[0], self.x[1])

    def steady_state_voltage(self, id_, iq, wm):
        """Steady-state dq voltages at operating point (di/dt = 0)."""
        P = self.P
        we = P.p * wm
        vd = P.R * id_ - we * P.Lq * iq
        vq = P.R * iq + we * (P.Ld * id_ + P.psi_pm)
        return vd, vq
