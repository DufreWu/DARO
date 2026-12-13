"""Optional plant model variants (simulation plant only; controllers keep their models).

By default the co-simulation plant uses the SAME mechanical, computing and battery models
and parameters as the controllers (validation level L1, see MODEL_INDEPENDENCE_REPORT.md).
The variants below replace or perturb plant components so that controller and plant
differ. They are selected by the `plant_model` config section, which is given to the plant
only, never to a controller:

  plant_model:
    battery_backend: nominal_ecm | lipo_ocv_ecm | independent_ecm
                                  # lipo_ocv_ecm: pseudo-OCV of cells 3/5 (legacy variant)
                                  # independent_ecm: rested OCV + 2RC of LiPo cells 3-4
                                  #   (battery_model/rested_ocv.py), never used by a controller
    battery_r_scale: 1.0          # L2: multiplies the plant's R0 (on top of cell variation)
    battery_capacity_scale: 1.0   # L2: true capacity Q_n x scale (BMS keeps rated Q_n)
    throughput: fit | table       # table = piecewise-linear lookup of the digitised data
    compute_power: null | util | measured   # plant-only computing power model
    compute_power_scale: 1.0      # L2
    motor_scale: 1.0              # L2: multiplies the motor power
    motor_const_w: 0.0            # L2: unmodelled constant load [W] (e.g. drivetrain losses)
    motor_turn_w_per_radps: 0.0   # L2: unmodelled turning load [W per rad/s of |yaw rate|]
    compute_platform: tx2 | orin_nx   # orin_nx: measured Orin NX APP-OP tables (cosim/orin_compute.py);
                                  # replaces throughput / compute_power / compute_power_scale lookups
    orin_mapping: cpu | gpu       # APP-OP optical flow on the CPU, or on the GPU (launch-file mapping)
    app_dt: missing | tx2_fit     # APP-DT has no measurement: QoS on APP-OP only, or the old TX2 fit

Labels:
  independent_ecm  L3 cross-data battery: OCV and resistances from cells 3-4, the controllers'
                corrected nominal from cells 1-2, validation on cell 5 (cell level only);
  lipo_ocv_ecm  L3 cross-data for the OCV only (held-out cells 3/5, pseudo-OCV; same 2RC
                structure, same R/tau data as the controller's ECM);
  table         L3 cross-model, SAME digitised data (different functional form only);
  orin_nx       L4 for APP-OP on the Orin NX (measured, recordings disjoint from the
                controllers' Orin nominal fit); APP-DT not available;
  the rest      L2 perturbations (artificial, no hardware data behind the magnitudes).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from envs.robot_env import ECMBattery, ECMParams, CPU_FREQ_GHZ, THR_C_REF, THR_MIN  # noqa: F401

DATA = Path(__file__).resolve().parent / 'data'
INDEPENDENT_BATTERY = DATA / 'battery_plant_independent.json'

DEFAULT_PLANT_MODEL = dict(battery_backend='nominal_ecm', battery_r_scale=1.0,
                           battery_capacity_scale=1.0, throughput='fit', compute_power=None,
                           compute_power_scale=1.0, motor_scale=1.0, motor_const_w=0.0,
                           motor_turn_w_per_radps=0.0, compute_platform='tx2', orin_mapping='cpu',
                           app_dt='missing')


def normalize(pm: Optional[dict]) -> dict:
    out = dict(DEFAULT_PLANT_MODEL)
    pm = dict(pm or {})
    unknown = set(pm) - set(out)
    if unknown:
        raise ValueError(f'unknown plant_model keys {sorted(unknown)}; use {sorted(out)}')
    out.update(pm)
    if out['battery_backend'] not in ('nominal_ecm', 'lipo_ocv_ecm', 'independent_ecm'):
        raise ValueError(f"battery_backend {out['battery_backend']!r}")
    if out['throughput'] not in ('fit', 'table'):
        raise ValueError(f"throughput {out['throughput']!r}")
    if out['compute_platform'] not in ('tx2', 'orin_nx'):
        raise ValueError(f"compute_platform {out['compute_platform']!r}")
    if out['orin_mapping'] not in ('cpu', 'gpu') or out['app_dt'] not in ('missing', 'tx2_fit'):
        raise ValueError(f"orin_mapping {out['orin_mapping']!r} / app_dt {out['app_dt']!r}")
    if out['compute_power'] not in (None, 'util', 'measured'):
        raise ValueError(f"compute_power {out['compute_power']!r}")
    return out


def is_nominal(pm: dict) -> bool:
    return normalize(pm) == DEFAULT_PLANT_MODEL


# --- battery: OCV table of the held-out LiPo cells --------------------------------------
class OcvTable:
    def __init__(self, path: Path = DATA / 'lipo_pack_ocv.json'):
        d = json.loads(Path(path).read_text())
        self.soc = np.asarray(d['soc_grid'], float)
        self.soh = np.asarray(d['soh_nodes'], float)[::-1]          # ascending
        self.v = np.asarray(d['ocv_pack_v'], float)[::-1]
        self.source = d.get('source') or d.get('description', str(path))

    def __call__(self, soc: float, soh: float) -> float:
        s = float(np.clip(soc, 0.0, 1.0))
        h = float(np.clip(soh, self.soh[0], self.soh[-1]))
        k = int(np.clip(np.searchsorted(self.soh, h), 1, len(self.soh) - 1))
        w = (h - self.soh[k - 1]) / (self.soh[k] - self.soh[k - 1])
        return float((1 - w) * np.interp(s, self.soc, self.v[k - 1]) + w * np.interp(s, self.soc, self.v[k]))


class LipoOcvECMBattery(ECMBattery):
    """Plant 2RC ECM whose OCV(SOC, SOH) comes from the held-out LiPo cells (OcvTable)."""
    table: OcvTable

    def _ocv(self) -> float:
        soh_shape = 1.0 - self.aging_shape * (1.0 - self.soh)
        return self.table(self.soc, soh_shape) + self.ocv_offset_v


def swap_battery(old: ECMBattery, pm: dict) -> ECMBattery:
    """Plant battery after env.reset(): backend class, R0 and capacity perturbations.
    State (SOC, SOH, RC voltages, temperature, cell variation) is carried over."""
    if pm['battery_backend'] == 'lipo_ocv_ecm':
        nb = LipoOcvECMBattery.__new__(LipoOcvECMBattery)
        nb.__dict__.update(old.__dict__)
        nb.table = OcvTable()
    elif pm['battery_backend'] == 'independent_ecm':
        nb = LipoOcvECMBattery.__new__(LipoOcvECMBattery)
        nb.__dict__.update(old.__dict__)
        nb.table = OcvTable(INDEPENDENT_BATTERY)
        r = old.robot
        nb.ecm = ECMParams.from_pulse_json(INDEPENDENT_BATTERY, pack_v_nom=r.V_nom,
                                           pack_capacity_ah=r.Q_n / 3600.0, cell_json=INDEPENDENT_BATTERY,
                                           voltage_min=old.ecm.voltage_min, current_max=old.ecm.current_max)
    else:
        nb = old
    nb.r0_scale *= float(pm['battery_r_scale'])
    cs = float(pm['battery_capacity_scale'])
    if cs != 1.0:
        q_n = nb.robot.Q_n
        nb.update_soh = (lambda soh, _b=nb, _q=q_n * cs: (setattr(_b, 'soh', float(soh)),
                                                          setattr(_b, 'Q_act', _q * float(soh))))
        nb.update_soh(nb.soh)
    nb.voltage_v = nb.ocv_v = nb._ocv()
    return nb


# --- computing: lookup table of the digitised throughput data ---------------------------
class ThroughputTable:
    """thr(s, f) piecewise linear in the load s = v c / THR_C_REF (columns v1..v5 at high
    complexity) and in f (the 11 DVFS levels). Missing cells of the digitised table (v2, v3,
    v5 between the end frequencies) are filled from the complete v1/v4 columns (linear in s)
    plus the end-frequency residual interpolated linearly in f. Outside s in [1, 5]: linear
    extrapolation in s, floored at THR_MIN."""

    def __init__(self, path: Path = DATA / 'throughput_table.csv'):
        rows = [ln for ln in Path(path).read_text().splitlines() if ln and not ln.startswith('#')]
        hdr = rows[0].split(',')
        a = np.array([[float(x) if x else np.nan for x in r.split(',')] for r in rows[1:]])
        self.f = a[:, 0] / 1000.0
        self.s = np.array([float(h[1:]) for h in hdr[1:]])
        t = a[:, 1:].copy()
        j1, j4 = list(self.s).index(1.0), list(self.s).index(4.0)
        base = lambda j: t[:, j1] + (self.s[j] - 1.0) / 3.0 * (t[:, j4] - t[:, j1])  # noqa: E731
        self.filled = np.isnan(t)
        for j in range(t.shape[1]):
            if not self.filled[:, j].any():
                continue
            b = base(j)
            ok = ~self.filled[:, j]
            res = np.interp(self.f, self.f[ok], (t[:, j] - b)[ok])
            t[:, j] = np.where(ok, t[:, j], b + res)
        self.t = t

    def __call__(self, speed: float, freq_ghz: float, complexity: float) -> float:
        s = max(0.0, float(speed) * float(complexity) / THR_C_REF)
        f = float(np.clip(freq_ghz, self.f[0], self.f[-1]))
        col = np.array([np.interp(f, self.f, self.t[:, j]) for j in range(len(self.s))])
        if s <= self.s[0]:
            v = col[0] + (s - self.s[0]) * (col[1] - col[0]) / (self.s[1] - self.s[0])
        elif s >= self.s[-1]:
            v = col[-1] + (s - self.s[-1]) * (col[-1] - col[-2]) / (self.s[-1] - self.s[-2])
        else:
            v = float(np.interp(s, self.s, col))
        return float(max(THR_MIN, v))


# --- mechanical: unmodelled terms -------------------------------------------------------
def motor_perturbation(pm: dict, motor_w: float, yaw_rate_abs: float, moving: bool) -> float:
    w = float(pm['motor_scale']) * motor_w
    if moving:
        w += float(pm['motor_const_w']) + float(pm['motor_turn_w_per_radps']) * abs(yaw_rate_abs)
    return w


# --- independent degradation evaluator --------------------------------------------------
@dataclass
class AhFade:
    k_per_efc: float
    k_cells: dict
    source: str

    @classmethod
    def load(cls, path: Path = DATA / 'lipo_ah_fade.json') -> 'AhFade':
        d = json.loads(Path(path).read_text())
        return cls(float(d['k_per_efc']), {k: float(v) for k, v in d['k_per_efc_cells'].items()},
                   d['source'])

    def delta_soh(self, discharged_ah: float, q_n_ah: float, soh0: float, k: Optional[float] = None):
        """SOH loss of one mission + its recharge (the charge half is in the EFC by definition)."""
        k = self.k_per_efc if k is None else float(k)
        efc = max(0.0, float(discharged_ah)) / max(q_n_ah * soh0, 1e-9)
        return float(soh0 * (1.0 - math.exp(-k * efc)))

    def band(self, discharged_ah: float, q_n_ah: float, soh0: float):
        vals = [self.delta_soh(discharged_ah, q_n_ah, soh0, k) for k in self.k_cells.values()]
        return min(vals), max(vals)
