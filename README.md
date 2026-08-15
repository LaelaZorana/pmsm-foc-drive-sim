# pmsm-foc-drive-sim

People assume you need Simulink to simulate a traction drive, but a dq frame PMSM model, field oriented control with cascaded PI loops, MTPA and field weakening, an SVPWM inverter in both ideal and switching flavours, a steady state induction motor model and a brushed DC motor with PI speed control all fit in plain numpy and scipy. Every result is validated against closed form answers in pytest. The whole thing targets EV style traction motors.

## Theory summary

Transforms are amplitude invariant. Clarke maps abc to alpha and beta with a 2/3 factor, and Park rotates by the electrical angle theta, so a balanced set of peak amplitude I appears as a constant dq vector of magnitude I.

PMSM in the rotor frame, motor convention:

    v_d = R i_d + L_d di_d/dt - w_e L_q i_q
    v_q = R i_q + L_q di_q/dt + w_e (L_d i_d + psi_pm)
    T_e = 1.5 p [ psi_pm i_q + (L_d - L_q) i_d i_q ]
    J dw_m/dt = T_e - T_load - B w_m,  w_e = p w_m

The second torque term is the reluctance torque. When L_q is larger than L_d it is positive for negative i_d, which is exactly why an IPM runs with a current angle ahead of the q axis.

Field oriented control feeds forward the cross coupling terms w_e L_q i_q and w_e times L_d i_d plus psi_pm, which leaves each axis as a first order plant 1 over L s plus R. A PI with Kp = L wc and Ki = R wc cancels the plant pole and gives a closed loop wc over s plus wc, so the bandwidth equals the design value. The speed loop uses Kp = J ws with the PI zero at ws/4, decimated 10x relative to the current loop. All PIs use back calculation anti windup, and the dq voltage vector is clamped to the SVPWM circle at V_dc over sqrt 3.

MTPA for a salient machine, given current magnitude I_s and dL = L_q - L_d:

    i_d = ( psi_pm - sqrt(psi_pm^2 + 8 dL^2 I_s^2) ) / (4 dL),  i_q = sqrt(I_s^2 - i_d^2)

Field weakening starts where the voltage runs out. Above base speed the steady state voltage magnitude exceeds V_max, so the reference moves along the constant torque hyperbola toward negative i_d until the voltage limit is met. If no point on the hyperbola inside the current circle satisfies it, the controller falls back to the max torque point on the intersection of the current circle and the voltage ellipse, and torque is reduced. The torque speed envelope is the max torque at each speed subject to both limits.

The induction motor is a per phase equivalent circuit reduced to a Thevenin source seen from the rotor branch. Torque is T(s) = 3 Vth^2 (Rr/s) / ( ws [ (Rth + Rr/s)^2 + (Xth + Xr)^2 ] ), and breakdown slip is s_max = Rr / sqrt(Rth^2 + (Xth + Xr)^2).

## Layout

    src/drives/transforms.py   clarke, inv_clarke, park, inv_park, abc_to_dq, dq_to_abc
    src/drives/pmsm.py         PMSMParams, PMSM (RK4 step, steady_state_voltage), torque()
    src/drives/foc.py          PIController, design_current_pi, design_speed_pi,
                               mtpa_currents, mtpa_angle, mtpa_for_torque,
                               field_weakening_currents, max_torque_at_speed,
                               torque_speed_envelope, FOCController
    src/drives/inverter.py     svpwm_limit, svpwm_duties, Inverter (ideal or switching)
    src/drives/induction.py    InductionParams, InductionMotor (torque_at_slip, breakdown)
    src/drives/dcmotor.py      DCMotorParams, DCMotor, design_dc_speed_pi
    examples/run_all.py        produces every figure in figures/ plus figures/summary.txt
    tests/test_drives.py       validation suite

## API sketch

    from drives import PMSMParams, PMSM, FOCController, Inverter
    P = PMSMParams(R=0.05, Ld=0.3e-3, Lq=0.6e-3, psi_pm=0.06, p=4, J=0.01, I_max=200, V_dc=400)
    m = PMSM(P); ctrl = FOCController(P, Ts=1e-4, current_bw_hz=1000, speed_bw_hz=20)
    vd, vq = ctrl.update(wm_ref, m.id, m.iq, m.wm, P.p * m.wm)
    m.step(vd, vq, T_load, dt)

Set `speed_loop=False` and write `ctrl.torque_ref` when you want torque control instead. `Inverter(V_dc, f_pwm, switching=True)` turns the ideal average value inverter into a sampled PWM one.

## Validation table (pytest, all passing)

| Test | Check | Result |
|---|---|---|
| Clarke/Park round trip | dq to abc to dq, 50 random points, plus amplitude invariance | error < 1e-12 |
| PMSM steady-state torque | RK4 model driven with analytic ss voltages converges to (i_d, i_q, T_e) | rel err < 1e-3 |
| Current loop bandwidth | -3 dB of closed loop vs 800 Hz design, and 63 percent rise time of discrete PI sim | within 2 percent / 5 percent |
| MTPA angle (salient, Ld 0.25 mH, Lq 0.70 mH) | closed form vs numeric torque maximisation, 4 current levels | within 0.05 A |
| Field weakening | reference honours current circle and voltage limit at 4 speeds | pass |
| Induction breakdown | argmax of T(s) vs closed-form s_max, T_max | 0.2 percent / 0.01 percent |

## Key numbers from examples (default parameters)

A torque step from 0 to 50 N m hits 63 percent in 0.2 ms, where the 1 kHz design predicts 0.16 ms plus one sample of delay, with 0.05 percent overshoot. A speed step to 300 rad/s overshoots 12 percent because of torque saturation plus the PI zero, dips 12 rad/s under a 20 N m load, and settles with zero steady state error. MTPA at 200 A gives i_d of -100 A, i_q of 173 A and 93.5 N m of torque. Base speed is about 5300 rpm at 400 V, peak power 65 kW, and 32.6 N m is still available at 2000 rad/s in field weakening. The induction motor breaks down at slip 0.136 with 183 N m, and starts with 55 N m.

## Run

    python -m pytest -q
    python examples/run_all.py     # writes figures/*.png and figures/summary.txt

Requires numpy, scipy, matplotlib, control, pytest.
