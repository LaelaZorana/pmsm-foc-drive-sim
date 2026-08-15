"""Field oriented control: PI loops, decoupling, MTPA, field weakening.

Current loop tuning by pole/zero cancellation: for plant 1/(L s + R) a PI with
Kp = L wc, Ki = R wc gives closed loop wc/(s + wc), i.e. first order with
bandwidth wc [rad/s]. Speed loop is tuned the same way on 1/(J s + B) with a
much lower bandwidth so the current loop looks ideal to it.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize_scalar, brentq

from .pmsm import PMSMParams, torque


class PIController:
    """Discrete PI with output saturation and back-calculation anti-windup."""

    def __init__(self, Kp, Ki, Ts, u_min=-np.inf, u_max=np.inf, Kaw=None):
        self.Kp, self.Ki, self.Ts = Kp, Ki, Ts
        self.u_min, self.u_max = u_min, u_max
        # back-calculation gain, default 1/Ti-ish
        self.Kaw = Kaw if Kaw is not None else (Ki / Kp if Kp > 0 else 0.0)
        self.integ = 0.0

    def reset(self):
        self.integ = 0.0

    def set_limits(self, u_min, u_max):
        self.u_min, self.u_max = u_min, u_max

    def update(self, ref, meas, ff=0.0):
        e = ref - meas
        u_unsat = self.Kp * e + self.integ + ff
        u = float(np.clip(u_unsat, self.u_min, self.u_max))
        # back-calculation: bleed the integrator by the amount of saturation
        self.integ += self.Ts * (self.Ki * e + self.Kaw * (u - u_unsat))
        return u


def design_current_pi(R, L, bandwidth_hz):
    wc = 2 * np.pi * bandwidth_hz
    return L * wc, R * wc


def design_speed_pi(J, B, bandwidth_hz, zero_ratio=4.0):
    """Speed PI: Kp = J ws sets the crossover at ws; the PI zero is placed at
    ws/zero_ratio (Ki = Kp ws / zero_ratio) so load disturbances are rejected
    within a few 1/ws instead of the very slow B-based cancellation design."""
    ws = 2 * np.pi * bandwidth_hz
    Kp = J * ws
    return Kp, Kp * ws / zero_ratio


# ---------------------------------------------------------------- MTPA

def mtpa_currents(P: PMSMParams, Is):
    """Closed-form MTPA (id, iq) for a given current magnitude Is (peak).

    For Lq > Ld (IPM):  id = (psi - sqrt(psi^2 + 8 (Lq-Ld)^2 Is^2)) / (4 (Lq-Ld))
    For Lq == Ld (SPM): id = 0.
    Sign of iq follows sign of Is.
    """
    dL = P.Lq - P.Ld
    Is_abs = abs(Is)
    if abs(dL) < 1e-12 or Is_abs == 0:
        return 0.0, float(Is)
    id_ = (P.psi_pm - np.sqrt(P.psi_pm ** 2 + 8 * dL ** 2 * Is_abs ** 2)) / (4 * dL)
    id_ = float(np.clip(id_, -Is_abs, 0.0))
    iq = np.sign(Is) * np.sqrt(max(Is_abs ** 2 - id_ ** 2, 0.0))
    return id_, float(iq)


def mtpa_angle(P: PMSMParams, Is):
    """MTPA current angle beta [rad] measured from the q axis toward negative d."""
    id_, iq = mtpa_currents(P, abs(Is))
    return float(np.arctan2(-id_, iq))


def mtpa_currents_numeric(P: PMSMParams, Is):
    """Brute-force MTPA by maximizing torque over the current angle (for validation)."""
    res = minimize_scalar(lambda b: -torque(P, -Is * np.sin(b), Is * np.cos(b)),
                          bounds=(0, np.pi / 2), method="bounded",
                          options={"xatol": 1e-10})
    b = res.x
    return -Is * np.sin(b), Is * np.cos(b)


def mtpa_for_torque(P: PMSMParams, T_ref):
    """Find current magnitude on the MTPA locus giving torque T_ref (clipped to I_max)."""
    if abs(T_ref) < 1e-12:
        return 0.0, 0.0
    T_max = torque(P, *mtpa_currents(P, P.I_max))
    if abs(T_ref) >= T_max:
        id_, iq = mtpa_currents(P, P.I_max)
        return id_, float(np.sign(T_ref) * iq)
    f = lambda Is: torque(P, *mtpa_currents(P, Is)) - abs(T_ref)
    Is = brentq(f, 0.0, P.I_max)
    id_, iq = mtpa_currents(P, Is)
    return id_, float(np.sign(T_ref) * iq)


# ---------------------------------------------------- field weakening

def voltage_limit(V_dc):
    """Peak phase voltage available with SVPWM (linear range)."""
    return V_dc / np.sqrt(3)


def ss_voltage_mag(P: PMSMParams, id_, iq, we):
    vd = P.R * id_ - we * P.Lq * iq
    vq = P.R * iq + we * (P.Ld * id_ + P.psi_pm)
    return np.hypot(vd, vq)


def field_weakening_currents(P: PMSMParams, T_ref, wm, V_max=None):
    """Current reference (id, iq) honoring current circle and voltage limit.

    Strategy (steady state, R included):
    1. Start on MTPA for T_ref.
    2. If voltage exceeds V_max at speed wm, move along the constant torque
       hyperbola toward more negative id (within the current circle) until
       the voltage limit is met.
    3. If no point on the hyperbola inside the circle meets the voltage limit,
       fall back to the intersection of the current circle and voltage limit
       (max torque available at that speed), i.e. torque is reduced.
    """
    if V_max is None:
        V_max = voltage_limit(P.V_dc)
    we = P.p * wm
    id0, iq0 = mtpa_for_torque(P, T_ref)
    if ss_voltage_mag(P, id0, iq0, we) <= V_max:
        return id0, iq0
    sgn = np.sign(T_ref) if T_ref != 0 else 1.0
    Tabs = abs(T_ref)

    def iq_of_id(id_):
        den = 1.5 * P.p * (P.psi_pm + (P.Ld - P.Lq) * id_)
        return Tabs / den if den > 0 else np.inf

    def vexcess(id_):
        return ss_voltage_mag(P, id_, sgn * iq_of_id(id_), we) - V_max

    # scan id from id0 down to -I_max, staying on the circle
    ids = np.linspace(id0, -P.I_max, 400)
    ok = None
    for a in ids:
        iq = iq_of_id(a)
        if np.hypot(a, iq) > P.I_max:
            break
        if vexcess(a) <= 0:
            ok = a
            break
    if ok is not None:
        # refine with brentq between previous grid point and ok
        idx = np.where(ids == ok)[0][0]
        lo, hi = ids[max(idx - 1, 0)], ok
        if idx > 0 and vexcess(lo) > 0:
            ok = brentq(vexcess, lo, hi)
        return float(ok), float(sgn * iq_of_id(ok))
    # fall back: max torque at circle/voltage intersection
    id_c, iq_c = max_torque_at_speed(P, wm, V_max)
    return id_c, float(sgn * iq_c)


def max_torque_at_speed(P: PMSMParams, wm, V_max=None):
    """Max torque operating point at speed wm subject to current circle and voltage limit.

    Searches the current angle on the I_max circle; if the whole circle violates
    the voltage limit, searches inside the circle (MTPV region) by shrinking Is.
    Returns (id, iq) with iq >= 0.
    """
    if V_max is None:
        V_max = voltage_limit(P.V_dc)
    we = P.p * wm
    best = (0.0, 0.0, -np.inf)
    for Is in np.linspace(P.I_max, 0.0, 121):
        betas = np.linspace(0, np.pi, 721)
        idv = -Is * np.sin(betas)
        iqv = Is * np.cos(betas)
        vmag = ss_voltage_mag(P, idv, iqv, we)
        feas = vmag <= V_max
        if not feas.any():
            continue
        T = torque(P, idv, iqv)
        T[~feas] = -np.inf
        k = int(np.argmax(T))
        if T[k] > best[2]:
            best = (float(idv[k]), float(iqv[k]), float(T[k]))
        # torque decreases with shrinking Is once feasible on outer circles; stop early
        if feas.any() and Is < P.I_max and best[2] > 0 and T[k] < best[2] * 0.999:
            break
    return best[0], best[1]


def torque_speed_envelope(P: PMSMParams, wm_array, V_max=None):
    out = np.array([torque(P, *max_torque_at_speed(P, w, V_max)) for w in wm_array])
    return np.clip(out, 0, None)


# ---------------------------------------------------- full controller

@dataclass
class FOCController:
    """Cascaded speed and current control for a PMSM.

    update(wm_ref, id_meas, iq_meas, wm, we) returns (vd, vq) references.
    Set speed_loop=False and drive torque_ref directly for a torque step.
    """
    P: PMSMParams
    Ts: float
    current_bw_hz: float = 1000.0
    speed_bw_hz: float = 20.0
    speed_loop: bool = True
    speed_decimation: int = 10
    torque_ref: float = 0.0
    use_field_weakening: bool = True
    log: dict = field(default_factory=lambda: {"id_ref": [], "iq_ref": [], "T_ref": []})

    def __post_init__(self):
        P = self.P
        Vmax = voltage_limit(P.V_dc)
        Kpd, Kid = design_current_pi(P.R, P.Ld, self.current_bw_hz)
        Kpq, Kiq = design_current_pi(P.R, P.Lq, self.current_bw_hz)
        self.pi_d = PIController(Kpd, Kid, self.Ts, -Vmax, Vmax)
        self.pi_q = PIController(Kpq, Kiq, self.Ts, -Vmax, Vmax)
        T_max = torque(P, *mtpa_currents(P, P.I_max))
        Kps, Kis = design_speed_pi(P.J, P.B, self.speed_bw_hz)
        self.pi_w = PIController(Kps, Kis, self.Ts * self.speed_decimation, -T_max, T_max)
        self.T_max = T_max
        self.Vmax = Vmax
        self._k = 0

    def update(self, wm_ref, id_meas, iq_meas, wm, we):
        P = self.P
        if self.speed_loop and self._k % self.speed_decimation == 0:
            self.torque_ref = self.pi_w.update(wm_ref, wm)
        self._k += 1
        if self.use_field_weakening:
            id_ref, iq_ref = field_weakening_currents(P, self.torque_ref, wm, self.Vmax)
        else:
            id_ref, iq_ref = mtpa_for_torque(P, self.torque_ref)
        # decoupling feed-forward terms
        ff_d = -we * P.Lq * iq_meas
        ff_q = we * (P.Ld * id_meas + P.psi_pm)
        vd = self.pi_d.update(id_ref, id_meas, ff_d)
        vq = self.pi_q.update(iq_ref, iq_meas, ff_q)
        # circular voltage limit: scale both to stay within Vmax, priority to d
        vmag = np.hypot(vd, vq)
        if vmag > self.Vmax:
            vd = float(np.clip(vd, -self.Vmax, self.Vmax))
            vq = float(np.sign(vq) * np.sqrt(max(self.Vmax ** 2 - vd ** 2, 0.0)))
        self.log["id_ref"].append(id_ref)
        self.log["iq_ref"].append(iq_ref)
        self.log["T_ref"].append(self.torque_ref)
        return vd, vq
