"""Loaders and drive cycle energy sanity."""
import numpy as np
import pytest

from drives.params import load_motor, load_drive_cycle, DATA_DIR
from drives.pmsm import PMSMParams, torque
from drives.induction import InductionParams
from drives.foc import mtpa_currents, corner_speed


MOTORS = ["prius_2010_ipm", "mild_hybrid_48v_pmsm", "drone_outrunner_2216",
          "industrial_induction_7p5kw"]


@pytest.mark.parametrize("name", MOTORS)
def test_load_every_motor(name):
    rec = load_motor(name)
    assert rec.name == name
    assert rec.source, "every motor file must carry a source note"
    if rec.type == "pmsm":
        assert isinstance(rec.params, PMSMParams)
    else:
        assert isinstance(rec.params, InductionParams)


def test_missing_motor_lists_available():
    with pytest.raises(FileNotFoundError, match="prius_2010_ipm"):
        load_motor("no_such_motor")


def test_prius_style_machine_is_at_order_of_magnitude():
    """Peak torque and corner speed should sit near the published Prius MG2
    figures, about 207 N m and a corner in the low thousands of rpm on the
    boosted link. Loose bounds, these are representative parameters."""
    rec = load_motor("prius_2010_ipm")
    P = rec.params
    T_max = torque(P, *mtpa_currents(P, P.I_max))
    assert 150 < T_max < 260
    rpm = corner_speed(P) * 60 / (2 * np.pi)
    assert 1500 < rpm < 4500
    # deep field weakening design: characteristic current inside the current
    # circle, but not exactly equal to I_max like the toolkit default
    assert P.psi_pm / P.Ld < P.I_max
    assert abs(P.psi_pm / P.Ld - P.I_max) > 5.0


def test_drone_outrunner_envelope_rolls_off():
    """The drone machine has psi/Ld above I_max, so unlike the toolkit default
    its torque envelope really collapses at speed."""
    from drives.foc import max_torque_at_speed
    P = load_motor("drone_outrunner_2216").params
    assert P.psi_pm / P.Ld > P.I_max
    w_c = corner_speed(P)
    T_low = torque(P, *max_torque_at_speed(P, 0.5 * w_c))
    T_high = torque(P, *max_torque_at_speed(P, 3.0 * w_c))
    assert T_high < 0.4 * T_low


def test_drone_outrunner_kv_consistency():
    """psi_pm was derived from KV 900: Kt = 60/(2 pi 900) = 0.0106 N m/A,
    and Kt = 1.5 p psi_pm for an SPM."""
    P = load_motor("drone_outrunner_2216").params
    Kt = 1.5 * P.p * P.psi_pm
    assert Kt == pytest.approx(60 / (2 * np.pi * 900), rel=0.05)


@pytest.mark.parametrize("name,duration,dist_km,vmax,vavg", [
    ("wltp_class3_synthetic", 1800, 23.27, 131.3, 46.5),
    ("us06_synthetic", 596, 12.89, 129.2, 77.9),
])
def test_drive_cycle_statistics(name, duration, dist_km, vmax, vavg):
    t, v = load_drive_cycle(name)
    assert len(t) == duration
    assert t[0] == 0 and np.allclose(np.diff(t), 1.0)
    assert v.sum() / 1000 == pytest.approx(dist_km, rel=0.005)
    assert v.max() * 3.6 == pytest.approx(vmax, abs=0.2)
    assert (v.sum() / 1000) / (duration / 3600) == pytest.approx(vavg, rel=0.01)
    assert v[0] == 0 and v[-1] == 0
    # accelerations stay in a passenger car range
    assert np.abs(np.diff(v)).max() < 4.0


def test_drive_cycle_energy_sanity():
    """Energy per km for the Prius style IPM over the WLTP shaped cycle should
    land in the range a compact hybrid electric machine draws, and regeneration
    must lower the battery draw compared with counting only positive power."""
    import importlib.util, pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "examples" / "drive_cycle_energy.py"
    spec = importlib.util.spec_from_file_location("dce", path)
    dce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dce)
    res = dce.run_cycle("prius_2010_ipm", "wltp_class3_synthetic")
    assert 60 < res["wh_per_km"] < 200
    positive_only = res["p_batt"].clip(min=0).sum() / 3.6e6 * 1000 / res["dist_km"]
    assert res["wh_per_km"] < positive_only
    # losses are never negative
    assert (res["p_loss"] >= 0).all()
    # power in the interior of an idle block is zero (edges of a stop carry
    # launch and braking torque at near zero speed, which is physical)
    v = res["v"]
    interior_idle = (v < 0.05) & (np.roll(v, 1) < 0.05) & (np.roll(v, -1) < 0.05)
    interior_idle[0] = interior_idle[-1] = False
    assert np.abs(res["p_batt"][interior_idle]).max() < 1.0
