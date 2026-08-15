import numpy as np
import pytest
import control as ct

from drives.transforms import clarke, inv_clarke, park, inv_park, abc_to_dq, dq_to_abc
from drives.pmsm import PMSMParams, PMSM, torque
from drives.foc import (design_current_pi, mtpa_currents, mtpa_currents_numeric,
                        mtpa_angle, PIController, field_weakening_currents,
                        ss_voltage_mag, voltage_limit)
from drives.induction import InductionParams, InductionMotor


def test_clarke_park_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        d, q, th = rng.normal(size=3)
        a, b, c = dq_to_abc(d, q, th)
        assert abs(a + b + c) < 1e-12
        d2, q2 = abc_to_dq(a, b, c, th)
        assert np.allclose([d, q], [d2, q2], atol=1e-12)
    # amplitude invariance: balanced set of peak I gives |i_dq| = I
    t = np.linspace(0, 1, 7)
    th = 2 * np.pi * 50 * t
    ia, ib, ic = 10 * np.cos(th), 10 * np.cos(th - 2 * np.pi / 3), 10 * np.cos(th + 2 * np.pi / 3)
    d, q = abc_to_dq(ia, ib, ic, th)
    assert np.allclose(d, 10.0) and np.allclose(q, 0.0, atol=1e-9)


def test_pmsm_steady_state_torque_vs_analytic():
    """Drive the model with the steady-state dq voltages at locked mechanical
    speed (large J) and check that currents and torque converge to the analytic point."""
    P = PMSMParams(J=1e6)
    m = PMSM(P)
    id_ref, iq_ref, wm = -40.0, 120.0, 200.0
    m.x[2] = wm
    vd, vq = m.steady_state_voltage(id_ref, iq_ref, wm)
    dt = 1e-6
    for _ in range(int(0.1 / dt)):
        m.step(vd, vq, 0.0, dt)
    T_analytic = 1.5 * P.p * (P.psi_pm * iq_ref + (P.Ld - P.Lq) * id_ref * iq_ref)
    assert m.id == pytest.approx(id_ref, rel=1e-3)
    assert m.iq == pytest.approx(iq_ref, rel=1e-3)
    assert m.torque == pytest.approx(T_analytic, rel=1e-3)
    assert torque(P, id_ref, iq_ref) == pytest.approx(T_analytic)


def test_current_loop_bandwidth_vs_design():
    R, L, bw = 0.05, 0.4e-3, 800.0
    Kp, Ki = design_current_pi(R, L, bw)
    plant = ct.tf([1], [L, R])
    pi = ct.tf([Kp, Ki], [1, 0])
    cl = ct.feedback(pi * plant, 1)
    w = np.logspace(2, 5, 3000)
    mag, _, _ = ct.frequency_response(cl, w)
    mag = np.squeeze(mag)
    w3 = w[np.argmin(abs(mag - 1 / np.sqrt(2)))]
    assert w3 / (2 * np.pi) == pytest.approx(bw, rel=0.02)

    # discrete simulation of the same loop: 63% rise time should be ~1/wc
    Ts = 1e-5
    pi_d = PIController(Kp, Ki, Ts, -1e3, 1e3)
    i, t, ts63 = 0.0, 0.0, None
    for k in range(int(0.02 / Ts)):
        v = pi_d.update(1.0, i)
        i += Ts * (v - R * i) / L
        t += Ts
        if ts63 is None and i >= 1 - np.exp(-1):
            ts63 = t
    assert ts63 == pytest.approx(1 / (2 * np.pi * bw), rel=0.05)


def test_mtpa_angle_vs_closed_form():
    P = PMSMParams(Ld=0.25e-3, Lq=0.70e-3, psi_pm=0.05)
    for Is in [20, 60, 120, 200]:
        id_c, iq_c = mtpa_currents(P, Is)
        id_n, iq_n = mtpa_currents_numeric(P, Is)
        assert id_c == pytest.approx(id_n, abs=0.05)
        assert iq_c == pytest.approx(iq_n, abs=0.05)
        # closed-form angle expression: sin(beta) = (-psi + sqrt(psi^2 + 8 dL^2 Is^2)) / (4 dL Is)
        dL = P.Lq - P.Ld
        sinb = (-P.psi_pm + np.sqrt(P.psi_pm ** 2 + 8 * dL ** 2 * Is ** 2)) / (4 * dL * Is)
        assert mtpa_angle(P, Is) == pytest.approx(np.arcsin(sinb), abs=1e-9)
    # SPM: angle zero
    assert mtpa_angle(PMSMParams(Ld=0.3e-3, Lq=0.3e-3), 100) == 0.0


def test_field_weakening_respects_limits():
    P = PMSMParams()
    Vmax = voltage_limit(P.V_dc)
    for wm in [100, 400, 800, 1200]:
        id_, iq = field_weakening_currents(P, 60.0, wm)
        assert np.hypot(id_, iq) <= P.I_max + 1e-6
        assert ss_voltage_mag(P, id_, iq, P.p * wm) <= Vmax * 1.001
        assert id_ <= 1e-9


def test_induction_breakdown_vs_closed_form():
    im = InductionMotor(InductionParams())
    s_max, T_max = im.breakdown()
    s = np.linspace(0.005, 1.0, 20000)
    T = im.torque_at_slip(s)
    k = np.argmax(T)
    assert s[k] == pytest.approx(s_max, rel=2e-3)
    assert T[k] == pytest.approx(T_max, rel=1e-4)
    assert im.torque_at_slip(1e-9) == pytest.approx(0.0, abs=1e-3)
