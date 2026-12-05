"""T-ASE P0-G: is DARO's predicted degradation benefit an artefact of evaluating with the
same Xu model it optimises?

The mission capacity loss is recomputed from (SOC0, SOC_end, mission time) under aging models
that differ from the controller's model (calendar ageing at 25 C; the temperature pathway is
negligible here, |dT| < 1 K, and the calendar share is ~2 %):

  xu        the controller's model (check: must agree with the logged delta_soh_ppm);
  wohler-b  S_delta = (dod / 0.87)^b, b in {1.0, 1.5, 2.0} (power-law DoD stress, rescaled to
            the same fade at the dataset protocol, DoD 0.87, SOC 0.5);
  sigma0 / sigma2   no / doubled average-SOC stress (k_sigma = 0, 2.08);
  full-charge  recharge to 100 % after the mission (charge half-cycle DoD = 1 - SOC_end).

For each model: mean dSOH per method and the paired relative difference DARO vs. each method
(scenario-cluster bootstrap CI).

    python -m evaluation.degradation_sensitivity --inputs logs/paper/benchmark_events/raw.jsonl \
        --out logs/tase_p0_fixed/degradation_sensitivity.md
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from . import EVAL_CONFIG  # noqa: F401  (sys.path)
from battery_model import _DEFAULT_AGING_PARAMS, _xu_fd_halfcycle, _xu_calendar_fd, _xu_s_sigma
from envs.scenarios import build_suite
from .tase_report import load, _cluster_boot

AP = dict(_DEFAULT_AGING_PARAMS)
T25 = 298.15
DOD_REF = 0.87


def _xu_sdelta(dod):
    return 1.0 / (AP['k_d1'] * dod ** AP['k_d2'] + AP['k_d3'])


def fd(model, soc0, soc_end, t_s, c_rate=1.0):
    dod = max(0.0, soc0 - soc_end)
    if dod <= 0:
        return 0.0
    avg = 0.5 * (soc0 + soc_end)
    ap = dict(AP)
    if model == 'sigma0':
        ap['k_sigma'] = 0.0
    if model == 'sigma2':
        ap['k_sigma'] = 2.0 * AP['k_sigma']

    def half(d, s):
        if model.startswith('wohler'):
            b = float(model.split('-')[1])
            sd = _xu_sdelta(DOD_REF) * (d / DOD_REF) ** b
            return 0.5 * ap['k_cyc'] * _xu_s_sigma(s, ap['k_sigma'], ap['sigma_ref']) * sd
        return _xu_fd_halfcycle(d, s, T25, **ap)

    cal = _xu_calendar_fd(soc0, soc_end, t_s, T25, **ap)
    if model == 'full-charge':
        d_ch = 1.0 - soc_end
        return (half(dod, avg) + cal + half(d_ch, 0.5 * (1.0 + soc_end))
                + _xu_calendar_fd(soc_end, 1.0, d_ch * 3600.0 / c_rate, T25, **ap))
    return half(dod, avg) + cal + half(dod, avg) + _xu_calendar_fd(soc_end, soc0, dod * 3600.0 / c_rate, T25, **ap)


MODELS = ('xu', 'wohler-1.0', 'wohler-1.5', 'wohler-2.0', 'sigma0', 'sigma2', 'full-charge')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--ref', default='DA-Lag-RLS (w=16000)')
    ap.add_argument('--policies', nargs='+',
                    default=['QoS-EPD', 'BA-EPD', 'BA-EPD+SOH', 'Lag-RLS', 'DA-Lag-RLS (w=16000)'])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    soc0 = {(s.family, s.name): s.soc0 for s in build_suite()}
    soh0 = {(s.family, s.name): s.soh for s in build_suite()}
    rows, _ = load(a.inputs, set(a.policies))
    D = {}
    for n, v in rows.items():
        for m in MODELS:
            D[(n, m)] = {k: 1e6 * soh0[k[:2]] * (1 - math.exp(-fd(m, soc0[k[:2]], r['final_soc'], r['mission_time_s'])))
                         for k, r in v.items()}
    L = ['# Degradation-model sensitivity (model-predicted capacity loss per mission)\n',
         'Check: mean |recomputed xu - logged| / logged = ' + ', '.join(
             f"{n}: {np.mean([abs(D[(n, 'xu')][k] - r['delta_soh_ppm']) / r['delta_soh_ppm'] for k, r in rows[n].items()]):.2%}"
             for n in a.policies if n in rows) + '\n',
         '| aging model | ' + ' | '.join(f'{n} [ppm]' for n in a.policies) + ' | ' +
         ' | '.join(f'DARO vs {n} [%]' for n in a.policies if n != a.ref) + ' |',
         '|---' * (1 + 2 * len(a.policies) - 1) + '|']
    for m in MODELS:
        cells = [f"{np.mean(list(D[(n, m)].values())):.2f}" for n in a.policies]
        for n in a.policies:
            if n == a.ref:
                continue
            ks = sorted(set(D[(n, m)]) & set(D[(a.ref, m)]))
            d = {k: 100 * (D[(a.ref, m)][k] - D[(n, m)][k]) / D[(n, m)][k] for k in ks}
            lo, hi = _cluster_boot(ks, d)
            cells.append(f"{np.mean(list(d.values())):+.2f} [{lo:+.2f}, {hi:+.2f}]")
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    Path(a.out).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
