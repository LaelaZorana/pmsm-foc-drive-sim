"""Vehicle energy over a drive cycle through the FOC drive operating points.

The vehicle model takes mass, rolling resistance, aero drag and wheel radius
from the motor file, converts the 1 Hz speed trace to required tractive force,
then to motor torque and speed through a fixed gear, and asks the drive's own
reference generator (MTPA plus field weakening, the same functions the
controller runs) for the dq operating point at every second. Losses are stator
copper, 1.5 R (id^2 + iq^2), plus a simple iron loss iron_coeff (w_e psi_s)^2.

Stated assumptions: quasi static operation at 1 Hz (current loop transients at
1 kHz bandwidth are three orders of magnitude faster than the cycle), lossless
gear and inverter, regenerated energy returns to the battery at full value,
torque demands beyond the drive envelope are clipped and counted. No thermal
model, no saturation, no dead time.

Run: python examples/drive_cycle_energy.py
"""
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drives.foc import field_weakening_currents, max_torque_at_speed, voltage_limit, ss_voltage_mag
from drives.params import load_motor, load_drive_cycle
from drives.pmsm import torque as em_torque

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

G = 9.81


def motor_losses(P, loss, id_, iq, we):
    p_cu = 1.5 * P.R * (np.asarray(id_) ** 2 + np.asarray(iq) ** 2)
    psi_s = np.hypot(P.Ld * np.asarray(id_) + P.psi_pm, P.Lq * np.asarray(iq))
    p_fe = loss.get("iron_coeff", 0.0) * (np.asarray(we) * psi_s) ** 2
    return p_cu + p_fe


def run_cycle(motor_name, cycle_name):
    rec = load_motor(motor_name)
    P, veh, loss = rec.params, rec.vehicle, rec.loss
    t, v = load_drive_cycle(cycle_name)
    a = np.gradient(v, t)
    m = veh["mass_kg"]
    F = (m * a
         + veh["Crr"] * m * G * (v > 0.1)
         + 0.5 * veh["air_density"] * veh["Cd"] * veh["frontal_area_m2"] * v ** 2)
    r_w, gr = veh["wheel_radius_m"], veh["gear_ratio"]
    wm = v / r_w * gr
    T_req = F * r_w / gr

    T_mot, p_loss, clipped = [], [], 0
    for Ti, wi in zip(T_req, wm):
        T_env = em_torque(P, *max_torque_at_speed(P, max(wi, 1e-3)))
        T_cmd = float(np.clip(Ti, -T_env, T_env))
        if abs(T_cmd - Ti) > 1e-6:
            clipped += 1
        id_, iq = field_weakening_currents(P, T_cmd, max(wi, 1e-3))
        T_mot.append(em_torque(P, id_, iq))
        p_loss.append(float(motor_losses(P, loss, id_, iq, P.p * wi)))
    T_mot, p_loss = np.array(T_mot), np.array(p_loss)
    p_mech = T_mot * wm
    p_batt = p_mech + p_loss  # negative p_mech regenerates, losses always drain
    dist_km = v.sum() / 1000.0
    e_batt_kwh = p_batt.sum() / 3.6e6  # 1 s samples
    return dict(t=t, v=v, wm=wm, T=T_mot, p_batt=p_batt, p_loss=p_loss,
                dist_km=dist_km, wh_per_km=1000.0 * e_batt_kwh / dist_km,
                clipped=clipped, rec=rec)


def efficiency_map(rec, n_w=60, n_t=60):
    P, loss = rec.params, rec.loss
    w_corner_est = voltage_limit(P.V_dc) / (P.p * np.hypot(*_mtpa_flux(P)))
    w_arr = np.linspace(w_corner_est * 0.02, w_corner_est * 3.0, n_w)
    T_env = np.array([em_torque(P, *max_torque_at_speed(P, w)) for w in w_arr])
    t_arr = np.linspace(1e-3, T_env.max(), n_t)
    eff = np.full((n_t, n_w), np.nan)
    for j, w in enumerate(w_arr):
        for i, Tq in enumerate(t_arr):
            if Tq > T_env[j]:
                continue
            id_, iq = field_weakening_currents(P, Tq, w)
            p_out = em_torque(P, id_, iq) * w
            p_l = float(motor_losses(P, loss, id_, iq, P.p * w))
            eff[i, j] = p_out / (p_out + p_l)
    return w_arr, t_arr, eff


def _mtpa_flux(P):
    from drives.foc import mtpa_currents
    id_, iq = mtpa_currents(P, P.I_max)
    return P.Ld * id_ + P.psi_pm, P.Lq * iq


def main():
    results = {}
    for cyc in ["wltp_class3_synthetic", "us06_synthetic"]:
        res = run_cycle("prius_2010_ipm", cyc)
        results[cyc] = res
        print(f"{cyc}: {res['dist_km']:.2f} km, {res['wh_per_km']:.1f} Wh/km "
              f"at the battery, {res['clipped']} of {len(res['t'])} samples torque clipped")

    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=False)
    for cyc, res in results.items():
        ax[0].plot(res["t"], res["v"] * 3.6, lw=0.8, label=cyc)
        ax[1].plot(res["t"], res["p_batt"] / 1e3, lw=0.6, label=cyc)
    ax[0].set_ylabel("speed [km/h]"); ax[0].legend(fontsize=8); ax[0].grid(True)
    ax[1].set_ylabel("battery power [kW]"); ax[1].set_xlabel("t [s]"); ax[1].legend(fontsize=8); ax[1].grid(True)
    fig.suptitle("Synthetic drive cycles through the Prius style IPM drive")
    fig.tight_layout(); fig.savefig(FIG / "drive_cycle_energy.png"); plt.close(fig)

    rec = results["wltp_class3_synthetic"]["rec"]
    w_arr, t_arr, eff = efficiency_map(rec)
    fig, ax = plt.subplots(figsize=(8, 5))
    pc = ax.pcolormesh(w_arr * 60 / (2 * np.pi), t_arr, eff * 100, cmap="viridis",
                       vmin=70, vmax=100, shading="auto")
    fig.colorbar(pc, label="efficiency [percent]")
    # overlay the cycle operating points
    for cyc, res in results.items():
        ax.plot(res["wm"] * 60 / (2 * np.pi), np.abs(res["T"]), ".", ms=2, alpha=0.4, label=cyc)
    ax.set_xlabel("speed [rpm]"); ax.set_ylabel("torque [N m]")
    ax.set_title("Efficiency map, copper plus simple iron loss, Prius style IPM")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "efficiency_map.png"); plt.close(fig)

    with open(FIG / "drive_cycle_summary.txt", "w") as f:
        for cyc, res in results.items():
            f.write(f"{cyc}_distance_km: {res['dist_km']:.3f}\n")
            f.write(f"{cyc}_wh_per_km: {res['wh_per_km']:.2f}\n")
            f.write(f"{cyc}_clipped_samples: {res['clipped']}\n")


if __name__ == "__main__":
    main()
