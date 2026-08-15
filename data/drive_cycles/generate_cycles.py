"""Generate the synthetic WLTP class 3 shaped and US06 shaped speed traces.

These are not the official cycles. Each trace is built from smooth synthetic
micro trips per phase, then a single scale factor per phase is solved by
bisection so the phase distance matches the published value while the phase
maximum speed is preserved by a forced plateau. Duration and maximum speed are
matched exactly, distance and therefore average speed to well under one
percent. Run this script from anywhere; it rewrites the two CSVs next to it.
"""
import csv
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def slew_limit(v, a_max):
    """Limit sample to sample speed change to a_max [m/s^2] in both directions."""
    out = np.array(v, dtype=float)
    for i in range(1, len(out)):
        out[i] = min(out[i], out[i - 1] + a_max)
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(out[i], out[i + 1] + a_max)
    return out


def phase_profile(T, vmax_kmh, dist_target_m, seed, idle_frac=0.15, peak_at=0.55,
                  a_max=1.6):
    """Synthesize a 1 Hz speed profile of duration T seconds with an exact
    plateau at vmax and distance dist_target_m, start and end at rest."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    x = t / (T - 1)
    # smooth undulating base in [0, 1]
    base = 0.45 + 0.25 * np.sin(2 * np.pi * (3 * x + rng.uniform(0, 1))) \
         + 0.18 * np.sin(2 * np.pi * (7 * x + rng.uniform(0, 1)))
    base = np.clip(base, 0.05, 1.0)
    # idle blocks at the start and near a random midpoint
    n_idle = int(idle_frac * T)
    base[: n_idle // 2] = 0.0
    mid = int(T * rng.uniform(0.35, 0.75))
    base[mid: mid + n_idle - n_idle // 2] = 0.0
    # forced plateau at the maximum
    pk = int(T * peak_at)
    base[pk: pk + max(6, T // 40)] = 1.0
    # ramp envelope so the trace starts and ends at rest
    env = np.minimum(1.0, np.minimum(t / 30.0, (T - 1 - t) / 25.0))
    base = base * np.clip(env, 0.0, 1.0)
    vmax = vmax_kmh / 3.6

    def smooth(v):
        k = np.ones(9) / 9.0
        s = np.convolve(v, k, mode="same")
        s[base == 0.0] = 0.0
        return s

    def profile(s):
        v = vmax * np.clip(s * base, 0.0, 1.0)
        v = smooth(v)
        # restore the exact plateau after smoothing
        v[pk: pk + max(6, T // 40)] = vmax
        v[0] = v[-1] = 0.0
        v = slew_limit(v, a_max)
        # the slew limiter only lowers speeds, so the plateau keeps vmax as
        # long as the ramp up to it is feasible, which the envelope guarantees
        return v

    lo, hi = 0.2, 12.0
    for _ in range(60):
        s = 0.5 * (lo + hi)
        d = profile(s).sum()  # 1 Hz, so sum of m/s is meters
        if d < dist_target_m:
            lo = s
        else:
            hi = s
    return profile(0.5 * (lo + hi))


def build_wltp():
    # phase duration [s], vmax [km/h], distance [m] of WLTP class 3b
    phases = [(589, 56.5, 3095, 1, 0.22),
              (433, 76.6, 4756, 2, 0.12),
              (455, 97.4, 7162, 3, 0.08),
              (323, 131.3, 8254, 4, 0.03)]
    v = np.concatenate([phase_profile(T, vm, d, seed, idle, 0.55)
                        for T, vm, d, seed, idle in phases])
    return v


def build_us06():
    # single aggressive phase: 596 s, vmax 129.2 km/h, 12.89 km
    return phase_profile(596, 129.2, 12890, 7, idle_frac=0.05, peak_at=0.45,
                         a_max=3.5)


def write(path, v):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "speed_kmh"])
        for i, vi in enumerate(v):
            w.writerow([i, f"{vi * 3.6:.2f}"])


def stats(v):
    d_km = v.sum() / 1000.0
    return dict(duration_s=len(v), distance_km=round(d_km, 2),
                vmax_kmh=round(v.max() * 3.6, 1),
                vavg_kmh=round(d_km / (len(v) / 3600.0), 1))


if __name__ == "__main__":
    wltp = build_wltp()
    us06 = build_us06()
    write(HERE / "wltp_class3_synthetic.csv", wltp)
    write(HERE / "us06_synthetic.csv", us06)
    print("wltp_class3_synthetic:", stats(wltp))
    print("us06_synthetic:", stats(us06))
