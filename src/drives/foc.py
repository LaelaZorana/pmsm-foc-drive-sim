"""Field oriented control: PI loops, decoupling, MTPA, field weakening.

Current loop tuning by pole/zero cancellation: for plant 1/(L s + R) a PI with
Kp = L wc, Ki = R wc gives closed loop wc/(s + wc), i.e. first order with
bandwidth wc [rad/s]. The speed loop is not a cancellation design: Kp = J ws
sets the crossover at ws and the PI zero sits at ws/4 so load disturbances are
rejected within a few 1/ws. Friction B is small enough at these bandwidths to
ignore in the speed design.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize_scalar, brentq

from .pmsm import PMSMParams, torque


class PIController:
    """Discrete PI with output saturation and back-calculation anti-windup."""

    def __init__(self, Kp, Ki, Ts, u_min=-np.inf, u_max=np.inf, Kaw=None):
        if Ts <= 0:
            raise ValueError("Ts must be positive")
        if u_min > u_max:
            raise ValueError("u_min must not exceed u_max")
        self.Kp, self.Ki, self.Ts = Kp, Ki, Ts
        self.u_min, self.u_max = u_min, u_max
        # back-calculation gain, default exactly 1/Ti = Ki/Kp
        # (Astrom and Hagglund suggest a tracking time between Ti and sqrt(Ti Td))
        self.Kaw = Kaw if Kaw is not None else (Ki / Kp if Kp > 0 else 0.0)
        self.integ = 0.0
        self._u = 0.0
        self._u_unsat = 0.0

    def reset(self):
        self.integ = 0.0
        self._u = 0.0
        self._u_unsat = 0.0

    def set_limits(self, u_min, u_max):
        if u_min > u_max:
            raise ValueError("u_min must not exceed u_max")
        self.u_min, self.u_max = u_min, u_max

    def update(self, ref, meas, ff=0.0):
        e = ref - meas
        u_unsat = self.Kp * e + self.integ + ff
        u = float(np.clip(u_unsat, self.u_min, self.u_max))
        # back-calculation: bleed the integrator by the amount of saturation
        self.integ += self.Ts * (self.Ki * e + self.Kaw * (u - u_unsat))
        self._u, self._u_unsat = u, u_unsat
        return u

    def commit(self, u_actual):
        """Re-run the back-calculation term against the output that was really
        applied. Call this when an outer clamp (for example the circular dq
        voltage limit) modifies the PI output after update() returned, so the
        integrator sees the true saturation instead of only its own limits."""
        self.integ += self.Ts * self.Kaw * (u_actual - self._u)
        self._u = u_actual


def design_current_pi(R, L, bandwidth_hz):
    wc = 2 * np.pi * bandwidth_hz
    return L * wc, R * wc


def design_speed_pi(J, bandwidth_hz, zero_ratio=4.0):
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
    Sign of iq follows sign of Is. Raises for Ld > Lq, where the MTPA id is
    positive and this expression does not apply.
    """
    dL = P.Lq - P.Ld
    if dL < -1e-12:
        raise ValueError("mtpa_currents assumes Lq >= Ld (IPM or SPM convention)")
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
    if not np.isfinite(T_ref):
        raise ValueError("T_ref must be finite")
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


def _iq_on_voltage_ellipse(P: PMSMParams, id_, we, V_max):
    """Positive iq on the steady-state voltage boundary |v(id, iq)| = V_max at
    the given id, or None if the boundary does not reach this id."""
    A = P.R ** 2 + (we * P.Lq) ** 2
    Bc = 2.0 * P.R * we * (P.psi_pm + (P.Ld - P.Lq) * id_)
    C = (P.R * id_) ** 2 + (we * (P.Ld * id_ + P.psi_pm)) ** 2 - V_max ** 2
    disc = Bc ** 2 - 4.0 * A * C
    if disc < 0:
        return None
    iq = (-Bc + np.sqrt(disc)) / (2.0 * A)
    return iq if iq >= 0 else None


def field_weakening_currents(P: PMSMParams, T_ref, wm, V_max=None):
    """Current reference (id, iq) honoring current circle and voltage limit.

    Strategy (steady state, R included):
    1. Start on MTPA for T_ref.
    2. If voltage exceeds V_max at speed wm, root-find along the constant
       torque hyperbola toward more negative id (within the current circle)
       for the point where the voltage limit is met exactly.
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
        # denominator is psi + (Ld - Lq) id, strictly positive for id <= 0
        den = 1.5 * P.p * (P.psi_pm + (P.Ld - P.Lq) * id_)
        return Tabs / den if den > 0 else np.inf

    def vexcess(id_):
        return ss_voltage_mag(P, id_, sgn * iq_of_id(id_), we) - V_max

    def circle_excess(id_):
        return np.hypot(id_, iq_of_id(id_)) - P.I_max

    # end of the usable hyperbola segment: current circle intersection or -I_max
    if circle_excess(-P.I_max) > 0:
        id_end = brentq(circle_excess, id0, -P.I_max) if circle_excess(id0) < 0 else id0
    else:
        id_end = -P.I_max
    if vexcess(id_end) <= 0:
        ok = brentq(vexcess, id0, id_end) if vexcess(id0) > 0 else id0
        return float(ok), float(sgn * iq_of_id(ok))
    # fall back: max torque at circle/voltage intersection
    id_c, iq_c = max_torque_at_speed(P, wm, V_max)
    return id_c, float(sgn * iq_c)


def _best_iq_at_id(P: PMSMParams, id_, we, V_max):
    """Largest feasible iq >= 0 at the given id under both limits, or None."""
    iq_circle = np.sqrt(max(P.I_max ** 2 - id_ ** 2, 0.0))
    iq_v = _iq_on_voltage_ellipse(P, id_, we, V_max)
    if iq_v is None:
        # voltage boundary does not reach this id; feasible only if the whole
        # column up to the circle is inside the voltage limit
        if ss_voltage_mag(P, id_, iq_circle, we) <= V_max:
            return iq_circle
        if ss_voltage_mag(P, id_, 0.0, we) <= V_max:
            return 0.0
        return None
    return min(iq_circle, iq_v)


def max_torque_at_speed(P: PMSMParams, wm, V_max=None):
    """Max torque operating point at speed wm subject to current circle and
    voltage limit. The optimum lies on the boundary of the feasible set, so a
    1-D search over id along the active boundary (current circle or voltage
    ellipse, whichever binds) replaces the old 2-D grid. Returns (id, iq) with
    iq >= 0, or (-I_max, 0) with zero torque if nothing is feasible."""
    if V_max is None:
        V_max = voltage_limit(P.V_dc)
    we = P.p * wm

    def negT(id_):
        iq = _best_iq_at_id(P, id_, we, V_max)
        if iq is None:
            return np.inf
        return -torque(P, id_, iq)

    # coarse bracket then golden-section refine
    ids = np.linspace(0.0, -P.I_max, 121)
    vals = np.array([negT(a) for a in ids])
    k = int(np.argmin(vals))
    if not np.isfinite(vals[k]):
        return -P.I_max, 0.0  # no feasible point: minimum-voltage point on the circle
    lo = ids[min(k + 1, len(ids) - 1)]
    hi = ids[max(k - 1, 0)]
    if lo != hi:
        res = minimize_scalar(negT, bounds=(min(lo, hi), max(lo, hi)),
                              method="bounded", options={"xatol": 1e-6})
        if np.isfinite(res.fun) and res.fun <= vals[k]:
            id_ = float(res.x)
            return id_, float(_best_iq_at_id(P, id_, we, V_max))
    id_ = float(ids[k])
    return id_, float(_best_iq_at_id(P, id_, we, V_max))


def torque_speed_envelope(P: PMSMParams, wm_array, V_max=None):
    out = np.array([torque(P, *max_torque_at_speed(P, w, V_max)) for w in wm_array])
    return np.clip(out, 0, None)


def corner_speed(P: PMSMParams, V_max=None):
    """Mechanical corner (base) speed [rad/s]: where the MTPA point at I_max
    first hits the voltage limit, resistance included. Found by root-finding,
    not by thresholding a sampled envelope."""
    if V_max is None:
        V_max = voltage_limit(P.V_dc)
    id_, iq = mtpa_currents(P, P.I_max)
    f = lambda wm: ss_voltage_mag(P, id_, iq, P.p * wm) - V_max
    return float(brentq(f, 1e-3, 1e5))


# ---------------------------------------------------- full controller

@dataclass
class FOCController:
    """Cascaded speed and current control for a PMSM.

    update(wm_ref, id_meas, iq_meas, wm, we) returns (vd, vq) references.
    Set speed_loop=False and drive torque_ref directly for a torque step.

    fw_margin keeps the field-weakening reference generator at a fraction of
    the SVPWM linear limit so the current PIs retain voltage headroom to
    regulate. The PIs and the final circular clamp still use the full limit.
    """
    P: PMSMParams
    Ts: float
    current_bw_hz: float = 1000.0
    speed_bw_hz: float = 20.0
    speed_loop: bool = True
    speed_decimation: int = 10
    torque_ref: float = 0.0
    use_field_weakening: bool = True
    fw_margin: float = 0.95
    log: dict = field(default_factory=lambda: {"id_ref": [], "iq_ref": [], "T_ref": []})

    def __post_init__(self):
        P = self.P
        Vmax = voltage_limit(P.V_dc)
        Kpd, Kid = design_current_pi(P.R, P.Ld, self.current_bw_hz)
        Kpq, Kiq = design_current_pi(P.R, P.Lq, self.current_bw_hz)
        self.pi_d = PIController(Kpd, Kid, self.Ts, -Vmax, Vmax)
        self.pi_q = PIController(Kpq, Kiq, self.Ts, -Vmax, Vmax)
        T_max = torque(P, *mtpa_currents(P, P.I_max))
        Kps, Kis = design_speed_pi(P.J, self.speed_bw_hz)
        self.pi_w = PIController(Kps, Kis, self.Ts * self.speed_decimation, -T_max, T_max)
        self.T_max = T_max
        self.Vmax = Vmax
        self.V_fw = self.fw_margin * Vmax
        self._k = 0

    def update(self, wm_ref, id_meas, iq_meas, wm, we):
        P = self.P
        if self.speed_loop and self._k % self.speed_decimation == 0:
            self.torque_ref = self.pi_w.update(wm_ref, wm)
        self._k += 1
        if self.use_field_weakening:
            id_ref, iq_ref = field_weakening_currents(P, self.torque_ref, wm, self.V_fw)
        else:
            id_ref, iq_ref = mtpa_for_torque(P, self.torque_ref)
        # keep the speed-loop windup limit honest above base speed: when field
        # weakening cannot deliver the requested torque, the achievable torque
        # becomes the saturation value for the next speed-loop update
        if self.speed_loop:
            T_ach = abs(torque(P, id_ref, iq_ref))
            if T_ach < abs(self.torque_ref) - 1e-6:
                lim = max(T_ach, 1e-3)
            else:
                lim = self.T_max
            self.pi_w.set_limits(-lim, lim)
        # decoupling feed-forward terms
        ff_d = -we * P.Lq * iq_meas
        ff_q = we * (P.Ld * id_meas + P.psi_pm)
        vd = self.pi_d.update(id_ref, id_meas, ff_d)
        vq = self.pi_q.update(iq_ref, iq_meas, ff_q)
        # circular voltage limit: scale to stay within Vmax with priority to d,
        # then feed the clamped values back through each PI's back-calculation
        # so the integrators see the true applied output
        vmag = np.hypot(vd, vq)
        if vmag > self.Vmax:
            vd = float(np.clip(vd, -self.Vmax, self.Vmax))
            vq = float(np.sign(vq) * np.sqrt(max(self.Vmax ** 2 - vd ** 2, 0.0)))
            self.pi_d.commit(vd)
            self.pi_q.commit(vq)
        self.log["id_ref"].append(id_ref)
        self.log["iq_ref"].append(iq_ref)
        self.log["T_ref"].append(self.torque_ref)
        return vd, vq
