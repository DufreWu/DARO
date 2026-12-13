"""Measured Jetson Orin NX computing plant (APP-OP), independent of the controllers' models.

Lookup tables built by cosim/analysis/orin_tables.py from the offline event-replay profiling
(orin/profile_orin.py, plant-calibration recordings, seed 7) of the ORIGINAL APP-OP stages
(Brebion et al. pipeline: edges -> denoising/filling -> distance surface -> optical flow):

    q_OP(N, f)      capacity throughput [batch/s]            (capacity mode)
    P(N, f)         module input power VDD_IN [W] at 25 batch/s input   (paced mode)
    u(N, f)         system CPU utilisation (8 cores) at 25 batch/s       (paced mode)
    latency(N, f)   mean batch latency [s] at 25 batch/s                (paced mode)

N = EVIS events per batch (used directly: no c_eq inversion, no controller function).
Interpolation: piecewise linear in N between the measured workload nodes of one frequency,
linear in f between measured frequencies. NO extrapolation: outside the measured N range the
value at the nearest node is held and the result is flagged (`n_beyond_measured`).

The controllers keep their analytical model (envs.robot_env, optionally the Orin nominal
parameters of envs/orin_nx_nominal.json fitted on DIFFERENT recordings, seed 8).

APP-DT: the real application (He et al. 2021) is not available, so no APP-DT measurement
exists. app_dt='missing' (default): both throughput entries are q_OP, i.e. the QoS is judged
on APP-OP only (flag `app_dt_missing` in every step); app_dt='tx2_fit': APP-DT from the old
fitted TX2 model (the controllers' own function, NOT independent).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from envs.robot_env import CPU_FREQ_GHZ, compute_throughput, events_complexity

DATA = Path(__file__).resolve().parent / 'data'
TABLES = {'cpu': DATA / 'orin_app_op_cpu.json', 'gpu': DATA / 'orin_app_op_gpu.json'}
ORIN_MAX_KHZ = 1984000
# controller DVFS level -> Orin cpufreq setting (identical except the top level: 2.0352 GHz
# is not available on the Orin NX, whose maximum is 1.984 GHz)
LEVEL_KHZ = [min(int(round(f * 1e6)), ORIN_MAX_KHZ) for f in CPU_FREQ_GHZ]
METRICS = ('q_op', 'p_in_w', 'util', 'lat_s')


class OrinTable:
    def __init__(self, path: Path):
        d = json.loads(Path(path).read_text())
        self.path, self.meta = Path(path), {k: v for k, v in d.items() if k != 'nodes'}
        self.khz = np.array(sorted(int(k) for k in d['nodes']), float)
        self.nodes = {int(k): {m: np.asarray(v[m], float) for m in ('n',) + METRICS}
                      for k, v in d['nodes'].items()}
        self.n_max = float(min(v['n'][-1] for v in self.nodes.values()))
        self.n_min = float(max(v['n'][0] for v in self.nodes.values()))

    def _at_level(self, khz: int, n: float) -> dict:
        nd = self.nodes[khz]
        return {m: float(np.interp(n, nd['n'], nd[m])) for m in METRICS}

    def __call__(self, n_events: float, khz: float) -> dict:
        n = float(np.clip(n_events, self.n_min, self.n_max))
        k = float(np.clip(khz, self.khz[0], self.khz[-1]))
        j = int(np.clip(np.searchsorted(self.khz, k), 1, len(self.khz) - 1))
        lo, hi = int(self.khz[j - 1]), int(self.khz[j])
        a, b = self._at_level(lo, n), self._at_level(hi, n)
        w = 0.0 if hi == lo else (k - lo) / (hi - lo)
        out = {m: (1 - w) * a[m] + w * b[m] for m in METRICS}
        out.update(n_beyond_measured=bool(n_events > self.n_max), n_below_measured=bool(n_events < self.n_min),
                   f_outside_measured=bool(khz < self.khz[0] or khz > self.khz[-1]))
        return out


class OrinComputeModel:
    """Drop-in replacement of plant.EventComputeModel (same evaluate() / ComputeResult)."""

    def __init__(self, robot, mapping: str = 'cpu', app_dt: str = 'missing', power_scale: float = 1.0,
                 table_path=None):
        if app_dt not in ('missing', 'tx2_fit'):
            raise ValueError(f'app_dt {app_dt!r}')
        self.p, self.mapping, self.app_dt = robot, mapping, app_dt
        self.table = OrinTable(table_path or TABLES[mapping])
        self.power_scale = float(power_scale)
        self.flags = dict(n_beyond_measured=0, f_outside_measured=0, periods=0)

    @staticmethod
    def level_khz(freq_ghz: float) -> int:
        k = int(np.argmin(np.abs(CPU_FREQ_GHZ - float(freq_ghz))))
        return LEVEL_KHZ[k]

    def evaluate(self, speed_mps: float, freq_ghz: float, n_events: float):
        from cosim.plant import ComputeResult
        khz = self.level_khz(freq_ghz)
        n = max(0.0, float(n_events)) if np.isfinite(n_events) else 0.0
        r = self.table(n, khz)
        q_op = r['q_op']
        if self.app_dt == 'tx2_fit':
            v = max(0.0, float(speed_mps))
            c = events_complexity(v, n) if n > 0 else 1.0
            q_dt = float(compute_throughput(v, float(freq_ghz), float(np.clip(c or 1.0, 0.5, 6.0))))
        else:
            q_dt = q_op
        self.flags['periods'] += 1
        self.flags['n_beyond_measured'] += int(r['n_beyond_measured'])
        self.flags['f_outside_measured'] += int(r['f_outside_measured'])
        f = khz / 1e6
        res = ComputeResult([q_dt, q_op][:self.p.n_apps] if self.p.n_apps == 2 else [q_op] * self.p.n_apps,
                            float(r['p_in_w']) * self.power_scale, float(r['util']), float(r['util'] * f),
                            float('nan'), False)
        res.extra = dict(orin_khz=khz, orin_lat_s=r['lat_s'], orin_n_beyond_measured=r['n_beyond_measured'],
                         app_dt_missing=self.app_dt == 'missing', compute_platform='orin_nx_' + self.mapping)
        return res
