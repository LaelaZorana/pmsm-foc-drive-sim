# Data

## motors/

Four parameter files, loadable with `drives.load_motor(name)`, each carrying
its own source note. None of them is a datasheet copy, and none of them
pretends to be. They're representative machines at published order of
magnitude, which every file states outright, and the reason they're here at all
is that they behave differently from the toolkit default and from each other.

| File | What it is | Why it is here |
|---|---|---|
| `prius_2010_ipm.json` | Traction IPM in the style of the 2010 Prius MG2, guided by the ORNL teardown reports. 217.8 N m peak, corner at 2337 rpm on the 650 V link. | Deep field weakening design with the characteristic current inside the current circle, and the vehicle section feeds the drive cycle example. |
| `mild_hybrid_48v_pmsm.json` | 48 V belt starter generator class machine, about 25 N m and 12 kW. | Low voltage, high current corner of the design space. |
| `drone_outrunner_2216.json` | 2216 900KV multirotor outrunner, surface magnet, psi_pm derived from the KV rating. | Its psi_pm/Ld sits above I_max, so its torque envelope genuinely collapses at speed, unlike the toolkit default whose psi_pm/Ld equals I_max exactly. |
| `industrial_induction_7p5kw.json` | 7.5 kW 400 V 50 Hz induction motor at typical datasheet values. | Exercises the induction loader path. |

## drive_cycles/

Two 1 Hz speed traces in CSV form with columns `time_s` and `speed_kmh`,
loadable with `drives.load_drive_cycle(name)`, and both are synthetic
approximations rather than the official cycles. `generate_cycles.py` in this
directory builds them out of smooth synthetic micro trips, with a bisection
solve so the overall statistics match the published cycle statistics and a slew
limiter holding accelerations to passenger car values, 1.6 m/s2 for the WLTP
shaped trace and 3.5 m/s2 for the US06 shaped one. The second by second profile
is invented, so if you're doing anything certification style, go and get the
official tabulated cycles.

Achieved statistics, checked in `tests/test_data.py`:

| Trace | Duration | Distance | Max speed | Average speed |
|---|---|---|---|---|
| `wltp_class3_synthetic.csv` | 1800 s | 23.27 km | 131.3 km/h | 46.5 km/h |
| published WLTP class 3b | 1800 s | 23.27 km | 131.3 km/h | 46.5 km/h |
| `us06_synthetic.csv` | 596 s | 12.89 km | 129.2 km/h | 77.9 km/h |
| published US06 | 596 s | 12.89 km | 129.2 km/h | 77.9 km/h |

The WLTP shaped trace also follows the four phase structure, low, medium, high
and extra high, and each phase matches the published phase duration, phase
distance and phase maximum speed, so it isn't only the totals that line up.
