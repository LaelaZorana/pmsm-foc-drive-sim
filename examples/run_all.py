"""Generate all figures into figures/. Run: python examples/run_all.py
Requires the package installed, for example pip install -e . from the repo root."""
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drives.transforms import inv_park, park
from drives.pmsm import PMSMParams, PMSM, torque
from drives.foc import (FOCController, mtpa_currents, torque_speed_envelope,
                        voltage_limit, max_torque_at_speed, corner_speed)
from drives.inverter import Inverter
from drives.induction import InductionParams, InductionMotor
from drives.dcmotor import DCMotorParams, DCMotor, design_dc_speed_pi

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "font.size": 9})
P = PMSMParams()
Ts = 1e-4      # control period (10 kHz)
summary = {}


def simulate(params, t_end, wm_ref_fn=None, T_ref_fn=None, T_load_fn=lambda t: 0.0,
             switching=False, dt=1e-5):
    """Closed-loop FOC simulation. Records at the control rate in rec and at
    the plant step dt in fine (torque and phase a voltage), so fast transients
    and PWM switching are visible at full resolution."""
    m = PMSM(params)
    ctrl = FOCController(params, Ts, speed_loop=wm_ref_fn is not None)
    inv = Inverter(params.V_dc, f_pwm=1 / Ts, switching=switching)
    inv.command(0.0, 0.0)
    n = int(round(t_end / dt))
    sub = int(round(Ts / dt))
    rec = {k: [] for k in ["t", "id", "iq", "wm", "T", "vd", "vq"]}
    fine = {k: [] for k in ["t", "T", "va", "id", "iq"]}
    vd = vq = 0.0
    for k in range(n):
        t = k * dt
        if k % sub == 0:
            if T_ref_fn is not None:
                ctrl.torque_ref = T_ref_fn(t)
            wref = wm_ref_fn(t) if wm_ref_fn else 0.0
            vd, vq = ctrl.update(wref, m.id, m.iq, m.wm, params.p * m.wm)
            va, vb = inv_park(vd, vq, m.theta_e)
            inv.command(va, vb)
        # applied voltage back to dq at the current angle
        va_ab = inv.output_alpha_beta(t)
        vd_a, vq_a = park(va_ab[0], va_ab[1], m.theta_e)
        m.step(vd_a, vq_a, T_load_fn(t), dt)
        fine["t"].append(t); fine["T"].append(m.torque)
        fine["va"].append(inv.output(t)[0])
        fine["id"].append(m.id); fine["iq"].append(m.iq)
        if k % sub == 0:
            rec["t"].append(t); rec["id"].append(m.id); rec["iq"].append(m.iq)
            rec["wm"].append(m.wm); rec["T"].append(m.torque)
            rec["vd"].append(vd); rec["vq"].append(vq)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["fine"] = {k: np.array(v) for k, v in fine.items()}
    return rec, ctrl


# 1. torque step at fixed speed (a separate params object with large J so the
#    speed barely moves, instead of mutating the shared defaults)
P_step = PMSMParams(J=1e3)
r, ctrl = simulate(P_step, 0.02, T_ref_fn=lambda t: 50.0 if t >= 0.002 else 0.0)
fig, ax = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
ax[0].plot(r["t"] * 1e3, r["T"], label="T_e"); ax[0].plot(r["t"] * 1e3, ctrl.log["T_ref"], "--", label="T_ref")
ax[0].set_ylabel("Torque [N m]"); ax[0].legend()
ax[1].plot(r["t"] * 1e3, r["id"], label="i_d"); ax[1].plot(r["t"] * 1e3, r["iq"], label="i_q")
ax[1].plot(r["t"] * 1e3, ctrl.log["id_ref"], "k--", lw=0.8); ax[1].plot(r["t"] * 1e3, ctrl.log["iq_ref"], "k--", lw=0.8)
ax[1].set_ylabel("Current [A]"); ax[1].legend()
ax[2].plot(r["t"] * 1e3, r["vd"], label="v_d"); ax[2].plot(r["t"] * 1e3, r["vq"], label="v_q")
ax[2].set_ylabel("Voltage [V]"); ax[2].set_xlabel("t [ms]"); ax[2].legend()
fig.suptitle("Torque step 0 to 50 N m at 2 ms (current loop bw 1 kHz, MTPA split)")
fig.tight_layout(); fig.savefig(FIG / "torque_step.png"); plt.close(fig)
# t63 from the fine (plant-step) record, linearly interpolated across the crossing
tf = r["fine"]["t"] - 0.002
Tf = r["fine"]["T"]
mask = tf >= 0
tf, Tf = tf[mask], Tf[mask]
j = int(np.argmax(Tf >= 0.632 * 50))
t63 = np.interp(0.632 * 50, [Tf[j - 1], Tf[j]], [tf[j - 1], tf[j]]) if j > 0 else tf[0]
summary["torque_step_t63_ms"] = t63 * 1e3
summary["torque_step_overshoot_pct"] = (Tf.max() / 50 - 1) * 100

# 2. speed step response with load step
r, ctrl = simulate(P, 0.6, wm_ref_fn=lambda t: 300.0 if t >= 0.01 else 0.0,
                   T_load_fn=lambda t: 20.0 if t >= 0.35 else 0.0)
fig, ax = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
ax[0].plot(r["t"], r["wm"] * 60 / (2 * np.pi)); ax[0].axhline(300 * 60 / (2 * np.pi), ls="--", c="k", lw=0.8)
ax[0].set_ylabel("Speed [rpm]")
ax[1].plot(r["t"], r["T"], label="T_e"); ax[1].plot(r["t"], ctrl.log["T_ref"], "--", label="T_ref"); ax[1].set_ylabel("Torque [N m]"); ax[1].legend()
ax[2].plot(r["t"], r["id"], label="i_d"); ax[2].plot(r["t"], r["iq"], label="i_q"); ax[2].set_ylabel("Current [A]"); ax[2].set_xlabel("t [s]"); ax[2].legend()
fig.suptitle("Speed step 0 to 300 rad/s at 10 ms, 20 N m load step at 350 ms (speed bw 20 Hz)")
fig.tight_layout(); fig.savefig(FIG / "speed_step.png"); plt.close(fig)
w = r["wm"]; t = r["t"]
seg = (t > 0.01) & (t < 0.35)
summary["speed_overshoot_pct"] = (w[seg].max() / 300 - 1) * 100
summary["speed_load_dip_rad_s"] = 300 - w[t > 0.35].min()
summary["speed_final_err_rad_s"] = 300 - w[-1]

# 3. MTPA locus and dq current trajectories with torque hyperbolas
Is = np.linspace(0, P.I_max, 200)
locus = np.array([mtpa_currents(P, i) for i in Is])
idg, iqg = np.meshgrid(np.linspace(-P.I_max, 20, 300), np.linspace(0, P.I_max, 300))
Tg = torque(P, idg, iqg)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
cs = ax.contour(idg, iqg, Tg, levels=np.arange(10, 200, 15), colors="gray", linewidths=0.6)
ax.clabel(cs, fmt="%d", fontsize=7)
th = np.linspace(0, np.pi / 2, 100)
ax.plot(-P.I_max * np.sin(th), P.I_max * np.cos(th), "k", label="current limit")
ax.plot(locus[:, 0], locus[:, 1], "r", lw=2, label="MTPA locus (closed form)")
Vmax = voltage_limit(P.V_dc)
offsets = {500: (6, 6), 800: (6, -12), 1200: (6, 6)}
for wm in [500, 800, 1200]:
    we = P.p * wm
    vd_ = P.R * idg - we * P.Lq * iqg; vq_ = P.R * iqg + we * (P.Ld * idg + P.psi_pm)
    ax.contour(idg, iqg, np.hypot(vd_, vq_), levels=[Vmax], colors="b", linewidths=0.8, linestyles="--")
    pt = max_torque_at_speed(P, wm)
    ax.plot(*pt, "bo", ms=4)
    ax.annotate(f"{wm} rad/s", pt, fontsize=7, textcoords="offset points", xytext=offsets[wm])
ax.set_xlabel("i_d [A]"); ax.set_ylabel("i_q [A]"); ax.set_aspect("equal")
ax.set_title("MTPA locus, torque hyperbolas, voltage ellipses")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "mtpa_locus.png"); plt.close(fig)
summary["mtpa_id_at_Imax_A"], summary["mtpa_iq_at_Imax_A"] = mtpa_currents(P, P.I_max)
summary["T_max_Nm"] = torque(P, *mtpa_currents(P, P.I_max))

# 4. dq current trajectory during a speed ramp into field weakening
r, ctrl = simulate(P, 1.2, wm_ref_fn=lambda t: min(1500.0, 3000.0 * t), T_load_fn=lambda t: 5.0)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
ax[0].plot(r["id"], r["iq"], lw=1, label="measured trajectory")
ax[0].plot(ctrl.log["id_ref"], ctrl.log["iq_ref"], "r--", lw=0.8, label="reference")
ax[0].plot(locus[:, 0], locus[:, 1], "g", lw=1, label="MTPA locus")
ax[0].plot(-P.I_max * np.sin(th), P.I_max * np.cos(th), "k", lw=0.8)
ax[0].set_xlabel("i_d [A]"); ax[0].set_ylabel("i_q [A]"); ax[0].set_aspect("equal"); ax[0].legend(fontsize=8)
ax[0].set_title("dq current trajectory, speed ramp 0 to 1500 rad/s")
ax[1].plot(r["t"], r["wm"], label="speed [rad/s]"); ax[1].plot(r["t"], r["T"] * 10, label="torque x10 [N m]")
ax[1].plot(r["t"], np.hypot(r["vd"], r["vq"]), label="|v_dq| [V]"); ax[1].axhline(Vmax, ls=":", c="k")
ax[1].set_xlabel("t [s]"); ax[1].legend(fontsize=8); ax[1].set_title("Speed, torque and voltage magnitude")
fig.tight_layout(); fig.savefig(FIG / "dq_current_trajectory.png"); plt.close(fig)

# 5. torque-speed envelope with field weakening
wm_arr = np.linspace(1, 2000, 120)
Tenv = torque_speed_envelope(P, wm_arr)
Tenv_mtpa_feasible = np.array([summary["T_max_Nm"] if
                               np.hypot(*PMSM(P).steady_state_voltage(*mtpa_currents(P, P.I_max), w)) <= Vmax else 0
                               for w in wm_arr])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(wm_arr * 60 / 2 / np.pi, Tenv, label="with field weakening")
ax[0].plot(wm_arr * 60 / 2 / np.pi, Tenv_mtpa_feasible, "--",
           label="voltage feasible at the MTPA point")
ax[0].set_xlabel("speed [rpm]"); ax[0].set_ylabel("max torque [N m]"); ax[0].legend()
ax[0].set_title("Torque-speed envelope (I_max 200 A, V_dc 400 V)")
ax[1].plot(wm_arr * 60 / 2 / np.pi, Tenv * wm_arr / 1e3); ax[1].set_xlabel("speed [rpm]"); ax[1].set_ylabel("max power [kW]")
ax[1].set_title("Power envelope (psi_pm/Ld = I_max, so power keeps rising)")
fig.tight_layout(); fig.savefig(FIG / "torque_speed_envelope.png"); plt.close(fig)
# corner speed by root finding: MTPA point at I_max hits the voltage limit
w_corner = corner_speed(P)
summary["corner_speed_rpm"] = w_corner * 60 / 2 / np.pi
summary["peak_power_kW"] = (Tenv * wm_arr).max() / 1e3
summary["torque_at_2000rads_Nm"] = Tenv[-1]

# 6. induction motor torque-speed
im = InductionMotor(InductionParams())
wm_i, T_i, s_i = im.torque_speed_curve()
s_max, T_max_i = im.breakdown()
Ist = np.abs([im.stator_current(s) for s in s_i])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(wm_i * 60 / 2 / np.pi, T_i); ax[0].axvline(im.w_sync * (1 - s_max) * 60 / 2 / np.pi, ls="--", c="r")
ax[0].axhline(T_max_i, ls="--", c="r", lw=0.8)
ax[0].set_xlabel("speed [rpm]"); ax[0].set_ylabel("torque [N m]")
ax[0].set_title(f"Induction motor torque-speed (breakdown s={s_max:.3f}, T={T_max_i:.1f} N m)")
ax[1].plot(s_i, Ist); ax[1].invert_xaxis(); ax[1].set_xlabel("slip"); ax[1].set_ylabel("stator current [A rms]")
ax[1].set_title("Stator current vs slip")
fig.tight_layout(); fig.savefig(FIG / "induction_torque_speed.png"); plt.close(fig)
summary["im_breakdown_slip"] = s_max; summary["im_breakdown_torque_Nm"] = T_max_i
summary["im_starting_torque_Nm"] = float(im.torque_at_slip(1.0))

# 7. DC motor speed step
Pd = DCMotorParams(); dc = DCMotor(Pd); Tsd = 1e-4
pi = design_dc_speed_pi(Pd, 5.0, Tsd)
t = np.arange(0, 1.0, Tsd); w_log = []; v_log = []
for tk in t:
    ref = 200.0 if tk >= 0.05 else 0.0
    v = pi.update(ref, dc.x[1])
    for _ in range(10):
        dc.step(v, 0.05 if tk >= 0.6 else 0.0, Tsd / 10)
    w_log.append(dc.x[1]); v_log.append(v)
fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
ax[0].plot(t, w_log); ax[0].axhline(200, ls="--", c="k", lw=0.8); ax[0].set_ylabel("speed [rad/s]")
ax[1].plot(t, v_log); ax[1].set_ylabel("armature V"); ax[1].set_xlabel("t [s]")
fig.suptitle("DC motor PI speed control (5 Hz bw), 0.05 N m load at 0.6 s")
fig.tight_layout(); fig.savefig(FIG / "dc_motor_speed_step.png"); plt.close(fig)
w_log = np.array(w_log)
summary["dc_overshoot_pct"] = (w_log[(t > 0.05) & (t < 0.6)].max() / 200 - 1) * 100

# 8. switching inverter check: plant step at T_pwm/200 so the 10 kHz carrier is
#    resolved (duty resolution 0.5 percent), voltage recorded at every plant step
dt_sw = Ts / 200
r, _ = simulate(P_step, 0.01, T_ref_fn=lambda t: 30.0, switching=True, dt=dt_sw)
tf = r["fine"]["t"] * 1e3
win = (tf >= 8.0) & (tf <= 9.0)  # one millisecond window, ten carrier periods
fig, ax = plt.subplots(3, 1, figsize=(7, 7))
ax[0].plot(tf[win], r["fine"]["va"][win], lw=0.7)
ax[0].set_ylabel("phase a to neutral voltage [V]"); ax[0].set_xlabel("t [ms]")
ax[0].set_title("Switched phase voltage, 1 ms window (10 carrier periods)")
ax[1].plot(tf[win], r["fine"]["id"][win], label="i_d"); ax[1].plot(tf[win], r["fine"]["iq"][win], label="i_q")
ax[1].legend(); ax[1].set_xlabel("t [ms]"); ax[1].set_title("dq current ripple in the same window")
ax[2].plot(tf, r["fine"]["id"], label="i_d"); ax[2].plot(tf, r["fine"]["iq"], label="i_q")
ax[2].legend(); ax[2].set_xlabel("t [ms]"); ax[2].set_title("Full 10 ms record")
fig.suptitle("Switching SVPWM inverter (10 kHz), torque ref 30 N m")
fig.tight_layout(); fig.savefig(FIG / "switching_inverter.png"); plt.close(fig)
summary["switching_ripple_iq_pkpk_A"] = float(
    r["fine"]["iq"][win].max() - r["fine"]["iq"][win].min())

with open(FIG / "summary.txt", "w") as f:
    for k, v in summary.items():
        f.write(f"{k}: {v:.6g}\n")
        print(f"{k}: {v:.6g}")
