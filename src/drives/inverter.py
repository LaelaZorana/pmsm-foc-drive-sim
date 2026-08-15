"""Two-level voltage source inverter with SVPWM.

Ideal mode: the commanded alpha/beta voltage vector is applied exactly if it
lies within the SVPWM hexagon linear range (magnitude <= Vdc/sqrt(3)); larger
vectors are scaled radially back to the limit.

Switching mode: min/max (SVPWM equivalent) zero-sequence injection gives duty
cycles for the three legs; a sampled PWM carrier produces switched pole
voltages, and the phase voltages follow from the pole voltages assuming an
isolated neutral.
"""
import numpy as np
from .transforms import inv_clarke, clarke


def svpwm_limit(v_alpha, v_beta, V_dc):
    """Clamp an alpha/beta vector to the SVPWM linear circle radius Vdc/sqrt(3)."""
    vmax = V_dc / np.sqrt(3)
    mag = np.hypot(v_alpha, v_beta)
    if mag > vmax:
        s = vmax / mag
        return v_alpha * s, v_beta * s, True
    return v_alpha, v_beta, False


def svpwm_duties(v_alpha, v_beta, V_dc):
    """Per-leg duty cycles [0,1] with min/max zero-sequence injection."""
    va, vb, vc = inv_clarke(v_alpha, v_beta)
    v0 = -0.5 * (max(va, vb, vc) + min(va, vb, vc))
    d = np.array([va, vb, vc]) + v0
    duties = 0.5 + d / V_dc
    return np.clip(duties, 0.0, 1.0)


class Inverter:
    def __init__(self, V_dc, f_pwm=10e3, switching=False):
        self.V_dc = V_dc
        self.f_pwm = f_pwm
        self.switching = switching
        self.T_pwm = 1.0 / f_pwm
        self.duties = np.full(3, 0.5)
        self.saturated = False
        self._v_ab = (0.0, 0.0)

    def command(self, v_alpha, v_beta):
        """Called once per control period; sets duties (switching) or stores vector."""
        va, vb, sat = svpwm_limit(v_alpha, v_beta, self.V_dc)
        self.saturated = sat
        self._v_ab = (va, vb)
        self.duties = svpwm_duties(va, vb, self.V_dc)

    def output(self, t):
        """Applied phase voltages (a, b, c) at time t (switching mode) or the
        average vector (ideal mode)."""
        if not self.switching:
            return inv_clarke(*self._v_ab)
        # triangular carrier, symmetric PWM
        ph = (t % self.T_pwm) / self.T_pwm
        carrier = 1.0 - abs(2.0 * ph - 1.0)  # rises 0 to 1 then falls to 0
        sw = (self.duties > carrier).astype(float)  # 1 = upper switch on
        pole = sw * self.V_dc
        vn = pole.mean()
        return tuple(pole - vn)

    def output_alpha_beta(self, t):
        if not self.switching:
            return self._v_ab
        return clarke(*self.output(t))
