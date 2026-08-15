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
    # independent: RK4 convergence of the currents to the commanded point
    assert m.id == pytest.approx(id_ref, rel=1e-3)
    assert m.iq == pytest.approx(iq_ref, rel=1e-3)
    # regression only: this recomputes the same torque formula as torque()
    T_analytic = 1.5 * P.p * (P.psi_pm * iq_ref + (P.Ld - P.Lq) * id_ref * iq_ref)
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

    # discrete simulation of the same loop: 63 percent rise time should be approximately 1/wc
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
        # independent: numeric torque maximisation vs the closed form
        id_c, iq_c = mtpa_currents(P, Is)
        id_n, iq_n = mtpa_currents_numeric(P, Is)
        assert id_c == pytest.approx(id_n, abs=0.05)
        assert iq_c == pytest.approx(iq_n, abs=0.05)
        # regression only, same closed form as the implementation:
        # sin(beta) = (-psi + sqrt(psi^2 + 8 dL^2 Is^2)) / (4 dL Is)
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


# ---------------------------------------------------------------- inverter

def test_svpwm_duties_zero_sequence_and_range():
    from drives.inverter import svpwm_duties
    rng = np.random.default_rng(1)
    V_dc = 400.0
    for _ in range(50):
        v = rng.uniform(-V_dc / np.sqrt(3), V_dc / np.sqrt(3), 2)
        d = svpwm_duties(v[0], v[1], V_dc)
        assert (d >= 0).all() and (d <= 1).all()
        # min/max injection centers the duties: max + min = 1
        assert d.max() + d.min() == pytest.approx(1.0, abs=1e-12)


def test_svpwm_limit_clamps_radially():
    from drives.inverter import svpwm_limit
    V_dc = 400.0
    vmax = V_dc / np.sqrt(3)
    va, vb, sat = svpwm_limit(0.3 * vmax, 0.2 * vmax, V_dc)
    assert not sat and va == 0.3 * vmax and vb == 0.2 * vmax
    va, vb, sat = svpwm_limit(2 * vmax, 1.5 * vmax, V_dc)
    assert sat
    assert np.hypot(va, vb) == pytest.approx(vmax, rel=1e-12)
    assert vb / va == pytest.approx(1.5 / 2, rel=1e-12)


def test_switching_inverter_average_matches_ideal():
    """The mean of the switched phase voltage over one carrier period equals
    the ideal (average value) inverter output for the same command."""
    from drives.inverter import Inverter
    V_dc = 400.0
    ideal = Inverter(V_dc, switching=False)
    sw = Inverter(V_dc, f_pwm=10e3, switching=True)
    rng = np.random.default_rng(2)
    n = 20000  # samples per carrier period for the average
    for _ in range(10):
        v = rng.uniform(-V_dc / np.sqrt(3) / np.sqrt(2), V_dc / np.sqrt(3) / np.sqrt(2), 2)
        ideal.command(*v); sw.command(*v)
        va_ideal = np.array(ideal.output(0.0))
        ts = (np.arange(n) + 0.5) / n * sw.T_pwm
        va_avg = np.mean([sw.output(t) for t in ts], axis=0)
        assert np.allclose(va_avg, va_ideal, atol=V_dc / n * 4)


def test_inverter_output_before_command_is_zero():
    from drives.inverter import Inverter
    inv = Inverter(400.0)
    assert inv.output(0.0) == (0.0, 0.0, 0.0)
    assert Inverter(400.0, switching=True).output(0.0) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- DC motor

def test_dc_motor_steady_state_vs_analytic():
    """Constant voltage: steady state current and speed from the circuit
    equations, independent of the RK4 model."""
    from drives.dcmotor import DCMotorParams, DCMotor
    P = DCMotorParams()
    m = DCMotor(P)
    v = 24.0
    for _ in range(int(2.0 / 1e-4)):
        m.step(v, 0.0, 1e-4)
    # steady state: i = (B v) / (R B + Kt^2), w = Kt v / (R B + Kt^2)
    den = P.R * P.B + P.Kt ** 2
    assert m.x[0] == pytest.approx(P.B * v / den, rel=1e-6)
    assert m.x[1] == pytest.approx(P.Kt * v / den, rel=1e-6)


def test_dc_speed_pi_tracks_and_rejects_load():
    from drives.dcmotor import DCMotorParams, DCMotor, design_dc_speed_pi
    P = DCMotorParams()
    m = DCMotor(P)
    Ts = 1e-4
    pi = design_dc_speed_pi(P, 5.0, Ts)
    t63 = None
    w_ref = 100.0
    for k in range(int(2.0 / Ts)):
        v = pi.update(w_ref, m.x[1])
        for _ in range(10):
            m.step(v, 0.02 if k * Ts >= 1.0 else 0.0, Ts / 10)
        if t63 is None and m.x[1] >= (1 - np.exp(-1)) * w_ref:
            t63 = k * Ts
    # 5 Hz bandwidth: 63 percent rise near 1/(2 pi 5) = 31.8 ms
    assert t63 == pytest.approx(1 / (2 * np.pi * 5.0), rel=0.30)
    # integral action removes the load induced speed error
    assert m.x[1] == pytest.approx(w_ref, rel=1e-3)


# ---------------------------------------------------------------- speed loop

def test_design_speed_pi_crossover():
    import control as ct
    from drives.foc import design_speed_pi
    J, bw = 0.01, 20.0
    Kp, Ki = design_speed_pi(J, bw)
    L = ct.tf([Kp, Ki], [1, 0]) * ct.tf([1], [J, 0])
    w = np.logspace(0, 4, 4000)
    mag = np.abs(np.squeeze(ct.frequency_response(L, w)[0]))
    wc = w[np.argmin(np.abs(mag - 1.0))]
    # the ws/4 zero raises the gain slightly, so the crossover sits a little
    # above ws; check within 15 percent
    assert wc == pytest.approx(2 * np.pi * bw, rel=0.15)


def test_foc_speed_loop_tracks_reference():
    """Closed loop FOC speed control settles on the reference with no steady
    state error and bounded overshoot."""
    from drives.pmsm import PMSMParams, PMSM
    from drives.foc import FOCController
    P = PMSMParams()
    m = PMSM(P)
    Ts, dt = 1e-4, 1e-5
    ctrl = FOCController(P, Ts)
    sub = int(round(Ts / dt))
    vd = vq = 0.0
    ws = []
    from drives.transforms import inv_park, park
    for k in range(int(0.5 / dt)):
        if k % sub == 0:
            vd, vq = ctrl.update(300.0, m.id, m.iq, m.wm, P.p * m.wm)
        m.step(vd, vq, 0.0, dt)
        ws.append(m.wm)
    ws = np.array(ws)
    assert ws[-1] == pytest.approx(300.0, rel=1e-3)
    assert ws.max() < 300.0 * 1.20


# ------------------------------------------------- FW optimality and torque

def test_max_torque_at_speed_vs_slsqp():
    """Independent check: constrained SLSQP on the same problem."""
    from scipy.optimize import minimize
    from drives.pmsm import PMSMParams, torque
    from drives.foc import max_torque_at_speed, voltage_limit, ss_voltage_mag
    P = PMSMParams()
    Vmax = voltage_limit(P.V_dc)
    for wm in [600.0, 1000.0, 1600.0]:
        we = P.p * wm
        res = minimize(lambda x: -torque(P, x[0], x[1]), x0=[-150.0, 50.0],
                       method="SLSQP",
                       constraints=[{"type": "ineq",
                                     "fun": lambda x: P.I_max ** 2 - x[0] ** 2 - x[1] ** 2},
                                    {"type": "ineq",
                                     "fun": lambda x: Vmax ** 2 - ss_voltage_mag(P, x[0], x[1], we) ** 2}],
                       options={"ftol": 1e-12, "maxiter": 300})
        T_slsqp = -res.fun
        T_mine = torque(P, *max_torque_at_speed(P, wm))
        assert T_mine == pytest.approx(T_slsqp, rel=2e-3)


def test_mtpa_for_torque_round_trip():
    from drives.pmsm import PMSMParams, torque
    from drives.foc import mtpa_for_torque, mtpa_currents
    P = PMSMParams()
    for T_ref in [5.0, 30.0, 60.0, -40.0]:
        id_, iq = mtpa_for_torque(P, T_ref)
        assert torque(P, id_, iq) == pytest.approx(T_ref, rel=1e-6)
    # beyond the capability it clips to the MTPA point at I_max
    id_, iq = mtpa_for_torque(P, 1e4)
    idm, iqm = mtpa_currents(P, P.I_max)
    assert (id_, iq) == (idm, iqm)


def test_foc_torque_step_steady_state():
    """Full FOCController tracking a torque reference at locked speed."""
    from drives.pmsm import PMSMParams, PMSM, torque
    from drives.foc import FOCController
    P = PMSMParams(J=1e3)
    m = PMSM(P)
    Ts, dt = 1e-4, 1e-5
    ctrl = FOCController(P, Ts, speed_loop=False)
    ctrl.torque_ref = 50.0
    sub = int(round(Ts / dt))
    vd = vq = 0.0
    for k in range(int(0.05 / dt)):
        if k % sub == 0:
            vd, vq = ctrl.update(0.0, m.id, m.iq, m.wm, P.p * m.wm)
        m.step(vd, vq, 0.0, dt)
    assert m.torque == pytest.approx(50.0, rel=1e-3)


def test_corner_speed_root_find():
    from drives.pmsm import PMSMParams
    from drives.foc import corner_speed, ss_voltage_mag, mtpa_currents, voltage_limit
    P = PMSMParams()
    wc = corner_speed(P)
    id_, iq = mtpa_currents(P, P.I_max)
    assert ss_voltage_mag(P, id_, iq, P.p * wc) == pytest.approx(voltage_limit(P.V_dc), rel=1e-9)
    # default machine: 4936 rpm, not the 5300 rpm a coarse grid suggests
    assert wc * 60 / (2 * np.pi) == pytest.approx(4936, abs=2)


def test_current_loop_discrete_at_control_rate():
    """The loop actually used in the examples runs at Ts = 1e-4 with a 1 kHz
    bandwidth, where the one sample delay costs real phase. The discrete rise
    time still lands near the design value, checked with a wider tolerance."""
    from drives.foc import design_current_pi, PIController
    R, L, bw = 0.05, 0.4e-3, 1000.0
    Kp, Ki = design_current_pi(R, L, bw)
    Ts = 1e-4
    pi = PIController(Kp, Ki, Ts, -1e3, 1e3)
    i, t63 = 0.0, None
    for k in range(int(0.02 / Ts)):
        v = pi.update(1.0, i)
        i += Ts * (v - R * i) / L
        if t63 is None and i >= 1 - np.exp(-1):
            t63 = (k + 1) * Ts
    assert t63 == pytest.approx(1 / (2 * np.pi * bw), abs=1.5 * Ts)


def test_pi_controller_validates_limits():
    with pytest.raises(ValueError):
        PIController(1.0, 1.0, 1e-4, 5.0, -5.0)
    with pytest.raises(ValueError):
        PIController(1.0, 1.0, -1e-4)


def test_mtpa_rejects_ld_greater_than_lq():
    with pytest.raises(ValueError):
        mtpa_currents(PMSMParams(Ld=0.7e-3, Lq=0.3e-3), 100.0)


def test_param_validation():
    with pytest.raises(ValueError):
        PMSMParams(Ld=0.0)
    with pytest.raises(ValueError):
        PMSMParams(p=0)
    from drives.foc import mtpa_for_torque
    with pytest.raises(ValueError):
        mtpa_for_torque(PMSMParams(), np.nan)


def test_induction_stator_current_at_zero_slip():
    im = InductionMotor(InductionParams())
    i0 = im.stator_current(0.0)  # magnetizing current, no ZeroDivisionError
    assert abs(i0) == pytest.approx(im.P.V_phase / abs(im.P.Rs + 1j * (im.P.Xs + im.P.Xm)), rel=1e-3)
