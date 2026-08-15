# pmsm-foc-drive-sim

The equations behind field oriented control fit on about a page, and most of
that page is further down this README. Writing them into code isn't the hard
part either. The hard part is proving the code is right, because a dq model
will integrate its way to a smooth confident wrong answer and never once
complain, so this repo is built around the checking rather than around the
simulating. The core physics and the controller design equations get checked
against closed form answers in pytest, and where no closed form exists to
check against, the simulation is pinned to independent optimisers and averaged
models instead, so the validation table below tells you which kind of check
every row is. Under all that sit PMSM, induction and brushed DC machine models
in plain numpy and scipy, with four motor parameter files and two synthetic
drive cycle traces feeding a vehicle energy example.

## Theory summary

The transforms are amplitude invariant, so Clarke maps abc to alpha and beta
with a 2/3 factor and Park rotates by the electrical angle theta, which means a
balanced set of peak amplitude I turns up as a constant dq vector of magnitude
I. Nothing to rescale afterwards.

PMSM in the rotor frame, motor convention:

    v_d = R i_d + L_d di_d/dt - w_e L_q i_q
    v_q = R i_q + L_q di_q/dt + w_e (L_d i_d + psi_pm)
    T_e = 1.5 p [ psi_pm i_q + (L_d - L_q) i_d i_q ]
    J dw_m/dt = T_e - T_load - B w_m,  w_e = p w_m

That second torque term is the reluctance torque, and when L_q is larger than
L_d it goes positive for negative i_d, which is exactly why an IPM runs with
its current angle ahead of the q axis.

Field oriented control feeds forward the cross coupling terms w_e L_q i_q and
w_e times L_d i_d plus psi_pm, and once those are out of the way each axis is
just a first order plant 1 over L s plus R. A PI with Kp = L wc and Ki = R wc
cancels the plant pole and leaves you a closed loop wc over s plus wc, so in
continuous time the bandwidth you designed for is the bandwidth you get.
Discrete time is less generous. At the 10 kHz control rate the examples use,
the one sample computation delay costs real phase at the 1 kHz design
bandwidth, so the discrete loop comes out a little slower than the continuous
prediction, and rather than paper over that the test suite checks both sample
rates with tolerances that say so. The speed loop uses Kp = J ws with the PI
zero at ws/4, decimated 10x relative to the current loop.

Saturation gets handled in three layers, because one layer is never enough.
Each current PI carries back calculation anti windup against its own limits,
then the final circular clamp to the SVPWM radius V_dc over sqrt 3 feeds the
clamped voltages back through that same back calculation term so the
integrators always see what was really applied, and the field weakening
reference generator aims at 95 percent of the linear limit so the current PIs
keep some headroom to regulate with. Above base speed the achievable torque
goes back to the speed PI as its saturation value, which stops the speed
integrator winding up against torque the drive can't deliver.

MTPA for a salient machine, given current magnitude I_s and dL = L_q - L_d:

    i_d = ( psi_pm - sqrt(psi_pm^2 + 8 dL^2 I_s^2) ) / (4 dL),  i_q = sqrt(I_s^2 - i_d^2)

Field weakening starts where the voltage runs out. Above base speed the steady
state voltage magnitude exceeds the limit, so the reference walks along the
constant torque hyperbola toward negative i_d until the voltage constraint is
met, and it gets there by root finding rather than grid scanning. Sometimes no
point on that hyperbola inside the current circle satisfies it at all, and then
the controller falls back to the maximum torque point on the boundary of the
feasible set, found by a one dimensional search over i_d along whichever
constraint binds, and torque is reduced. The torque speed envelope is that
maximum at each speed.

The induction motor is a per phase equivalent circuit reduced to a Thevenin
source seen from the rotor branch, so torque is T(s) = 3 Vth^2 (Rr/s) / ( ws [
(Rth + Rr/s)^2 + (Xth + Xr)^2 ] ), and breakdown slip is s_max = Rr /
sqrt(Rth^2 + (Xth + Xr)^2).

## A design choice worth naming

If you look at the example power envelope and wonder why it keeps rising
instead of rolling off, that isn't the toolkit flattering itself. The default
PMSMParams machine has psi_pm/Ld = 0.06/0.3e-3 = 200 A, exactly equal to I_max,
which is the optimal field weakening design point where the characteristic
current sits right on the current limit circle and the constant power speed
range is theoretically unbounded. It's a deliberate choice rather than a
coincidence, and it isn't what every machine looks like. The drone outrunner in
data/motors/ has psi_pm/Ld well above I_max, so its envelope really does
collapse at speed, and the tests check that it does.

## Layout

    src/drives/transforms.py   clarke, inv_clarke, park, inv_park, abc_to_dq, dq_to_abc
    src/drives/pmsm.py         PMSMParams, PMSM (RK4 step, steady_state_voltage), torque()
    src/drives/foc.py          PIController, design_current_pi, design_speed_pi,
                               mtpa_currents, mtpa_angle, mtpa_for_torque,
                               field_weakening_currents, max_torque_at_speed,
                               corner_speed, torque_speed_envelope, FOCController
    src/drives/inverter.py     svpwm_limit, svpwm_duties, Inverter (ideal or switching)
    src/drives/induction.py    InductionParams, InductionMotor (torque_at_slip, breakdown)
    src/drives/dcmotor.py      DCMotorParams, DCMotor, design_dc_speed_pi
    src/drives/params.py       load_motor, load_drive_cycle for the files under data/
    data/motors/               four motor parameter files with source notes
    data/drive_cycles/         synthetic WLTP class 3 and US06 shaped 1 Hz traces
    examples/run_all.py        produces every drive figure in figures/ plus summary.txt
    examples/drive_cycle_energy.py  vehicle energy over the cycles, efficiency map
    tests/                     validation suite

## API sketch

    from drives import PMSMParams, PMSM, FOCController, Inverter, load_motor
    P = PMSMParams(R=0.05, Ld=0.3e-3, Lq=0.6e-3, psi_pm=0.06, p=4, J=0.01, I_max=200, V_dc=400)
    m = PMSM(P); ctrl = FOCController(P, Ts=1e-4, current_bw_hz=1000, speed_bw_hz=20)
    vd, vq = ctrl.update(wm_ref, m.id, m.iq, m.wm, P.p * m.wm)
    m.step(vd, vq, T_load, dt)

Set `speed_loop=False` and write `ctrl.torque_ref` when you want torque control
instead, and `Inverter(V_dc, f_pwm, switching=True)` swaps the ideal average
value inverter for a sampled PWM one. `load_motor("prius_2010_ipm")` hands back
a record whose params field is a ready PMSMParams instance.

## Validation table

When a test recomputes the same formula the code already ran, all you learn is
that the code agrees with itself, so the table marks each check as independent,
meaning the reference value comes from a different method than the
implementation, or regression, meaning it only pins the current behaviour. Two
rows are regression, and they say so. One row is honestly a mix of the two,
because the induction breakdown check shares the Thevenin reduction with the
implementation while the curve search around it stays independent, and that row
says so as well.

| Test | Check | Kind |
|---|---|---|
| Clarke/Park round trip | dq to abc to dq, 50 random points, amplitude invariance | independent |
| PMSM steady state currents | RK4 model driven with analytic ss voltages converges to the commanded point | independent |
| PMSM torque value | same formula as the implementation | regression |
| Current loop bandwidth | -3 dB point vs design, discrete rise time at 100 kHz and at the 10 kHz rate the examples use | independent |
| MTPA | closed form vs numeric torque maximisation at 4 current levels | independent |
| MTPA angle expression | same closed form as the implementation | regression |
| Field weakening feasibility | reference honours current circle and voltage limit at 4 speeds | independent |
| Max torque at speed | against SLSQP with both constraints at 3 speeds | independent |
| mtpa_for_torque | torque round trip and clip behaviour | independent |
| Corner speed | root of the voltage equation, 4936 rpm for the default machine | independent |
| SVPWM duties | zero sequence centering, range, radial clamp | independent |
| Switching inverter | period average of the switched voltage matches the ideal inverter | independent |
| FOCController | torque step steady state, full speed loop tracking and overshoot | independent |
| DC motor | steady state vs circuit algebra, PI rise time and load rejection | independent |
| Induction breakdown | argmax of T(s) vs closed form s_max, T_max | shared Thevenin, curve check independent |
| Data loaders and cycles | all four motor files load, cycle statistics match the published values, energy sanity | independent |

## Key numbers from examples

Every number here comes straight out of `figures/summary.txt` with the default
machine. A torque step from 0 to 50 N m reaches 63 percent in 0.19 ms, measured
at plant step resolution and interpolated, while the 1 kHz first order
prediction would say 0.16 ms plus a sample of delay. The two don't agree, and
that's fine. The step is voltage limited at its start, so the linear prediction
is only an approximation and the measured number is the honest one to quote. A
speed step to 300 rad/s overshoots 11.9 percent, which is torque saturation and
the PI zero together rather than a tuning mistake, dips 12.1 rad/s under a
20 N m load and comes back with zero steady state error. MTPA at 200 A puts
i_d at -100 A and i_q at 173 A for 93.5 N m. Half the current budget goes to
i_d there. That half isn't wasted, it's what buys the reluctance torque, so
the same 200 A of copper and inverter silicon makes more torque than the
magnet on its own ever could. Corner speed, the point where the MTPA current
at 200 A first hits the voltage limit with resistance included, is 4936 rpm at
400 V, which is where the machine stops being current limited and starts being
voltage limited, so every rpm past it has to be bought with negative i_d. It's
found by root finding rather than by thresholding a sampled envelope, so it
doesn't shift when you change the plot resolution. Peak power over the plotted
range is 65.3 kW, and there's still 32.7 N m available at 2000 rad/s in field
weakening. Multiply those last two and you get the peak power back, which is
the flat envelope from the design choice above showing up in the numbers
instead of only in the prose. The switching inverter example resolves the
10 kHz carrier with 200 plant steps per period, so the ripple isn't an
artefact of coarse stepping, and it comes out at about 1 A of peak to peak i_q
ripple at the carrier frequency. Against a 200 A machine that's noise. The
induction motor breaks down at slip 0.136 with 183 N m and starts with 55 N m,
so a direct start gives you under a third of what the machine can do once it's
already turning.

Over the synthetic WLTP shaped cycle the Prius style IPM drive draws 98.5 Wh
per km at the battery terminals with full value regeneration, and 121.4 Wh per
km over the US06 shaped trace. Don't hold those up against a window sticker.
They cover motor copper and iron loss only, so they sit below published vehicle
level consumption, which also has to pay for the inverter, the battery, the
gearbox and the auxiliaries.

## Limitations

The machine model has constant inductances, so there's no magnetic saturation
and no core loss inside the dynamic model, though the drive cycle example does
add a simple iron loss term at the operating point level, stated in the example
docstring. There's no temperature dependence, no inverter dead time, and no
sensor delay or noise, and the current loop design is continuous time with the
discrete penalty tested rather than designed for. The field weakening reference
generator leans on steady state voltage equations with a fixed 95 percent
margin instead of a closed loop voltage regulator. The drive cycle traces are
synthetic shapes matching published statistics, not the official tabulated
cycles, and the vehicle example is quasi static at 1 Hz with a lossless gear
and inverter.

## Run

    pip install -e .
    python -m pytest -q
    python examples/run_all.py             # drive figures and figures/summary.txt
    python examples/drive_cycle_energy.py  # cycle energy figures and drive_cycle_summary.txt

Dependencies are declared in pyproject.toml, numpy, scipy, matplotlib and
control, plus pytest for the test suite, and the same set is mirrored in
requirements.txt because that's what continuous integration installs before it
runs the suite on Python 3.11 and 3.12. MIT license.
