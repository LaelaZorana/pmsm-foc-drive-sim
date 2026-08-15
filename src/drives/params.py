"""Loaders for the parameter and drive cycle files under data/.

load_motor returns a MotorRecord whose params field is a ready PMSMParams or
InductionParams instance, with the loss and vehicle sections passed through as
plain dicts. load_drive_cycle returns time and speed arrays from the 1 Hz CSV
traces in data/drive_cycles/.
"""
import csv
import json
import pathlib
from dataclasses import dataclass

import numpy as np

from .pmsm import PMSMParams
from .induction import InductionParams

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"


@dataclass
class MotorRecord:
    name: str
    type: str
    description: str
    source: str
    params: object          # PMSMParams or InductionParams
    loss: dict
    vehicle: dict


def _resolve(name_or_path, subdir, suffix):
    p = pathlib.Path(name_or_path)
    if p.suffix == suffix and p.exists():
        return p
    p = DATA_DIR / subdir / f"{name_or_path}{suffix}"
    if not p.exists():
        available = sorted(q.stem for q in (DATA_DIR / subdir).glob(f"*{suffix}"))
        raise FileNotFoundError(f"{name_or_path!r} not found, available: {available}")
    return p


def load_motor(name_or_path):
    """Load a motor parameter file by name (from data/motors/) or path."""
    path = _resolve(name_or_path, "motors", ".json")
    with open(path) as f:
        raw = json.load(f)
    mtype = raw["type"]
    elec = dict(raw["electrical"])
    if mtype == "pmsm":
        params = PMSMParams(**elec)
    elif mtype == "induction":
        params = InductionParams(**elec)
    else:
        raise ValueError(f"unknown motor type {mtype!r} in {path}")
    return MotorRecord(name=raw["name"], type=mtype,
                       description=raw.get("description", ""),
                       source=raw.get("source", ""),
                       params=params,
                       loss=raw.get("loss", {}),
                       vehicle=raw.get("vehicle", {}))


def load_drive_cycle(name_or_path):
    """Load a 1 Hz drive cycle CSV, returning (t [s], v [m/s]) arrays.

    The CSV format is two columns, time_s and speed_kmh, with a header row.
    """
    path = _resolve(name_or_path, "drive_cycles", ".csv")
    t, v = [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t.append(float(row["time_s"]))
            v.append(float(row["speed_kmh"]) / 3.6)
    t, v = np.array(t), np.array(v)
    if len(t) < 2 or not np.allclose(np.diff(t), 1.0):
        raise ValueError(f"{path} is not a 1 Hz trace")
    if (v < 0).any():
        raise ValueError(f"{path} contains negative speeds")
    return t, v
