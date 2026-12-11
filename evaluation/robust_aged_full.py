"""T-ASE P0-G/RQ3 robustness family 'aged_full': aged battery, FULL charge, long mission.

The benchmark's aged scenarios all start at low SOC (tight / combined / degradation), where the
OCV is steep and the SOH is easily identifiable; the full-charge families use SOH = 1 only.
This targeted family tests the SOH-awareness claim where it is hardest: SOC0 = 1, SOH
{1.0, 0.9, 0.8}, c {1, 2, 3}, and the mission length chosen so that the usable energy above the
reserve is k = 1.0 x the energy-optimal mission energy (as 'tight', but via the distance).
Not part of the main suite (no change of the scenario distribution); 5 seeds each (missions of 30-50 km).

    python -m evaluation.robust_aged_full --workers 18 --out logs/tase_p0_fixed/aged_full
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

from . import EVAL_CONFIG
from .benchmark import _episode
from envs.robot_env import tight_soc_init
from envs.scenarios import Scenario

POLICIES = ['QoS-EPD', 'BA-EPD', 'BA-EPD+SOH', 'SOH-Grid', 'Lag-RLS', 'DA-Lag-RLS (w=16000)',
            'DARO w/o SOH est', 'DARO GT-SOH']
BASE_SEED = 7000          # disjoint from the main suite's seeds (42 + 1000 k + i, k < 159)


def distance_for(soh, c, k):
    """Distance whose energy-optimal mission needs 1/k of the energy above the reserve at SOC0 = 1."""
    lo, hi = 1000.0, 80000.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if tight_soc_init({}, soh, c, mid, k) < 0.999:
            lo = mid
        else:
            hi = mid
    return round(lo, 0)


VAL_SEED = 60000         # validation suite (P0-G5 fix design): disjoint grid and seeds


def suite(val=False):
    """Test grid (default) or the disjoint validation grid used to check the P0-G5 fix."""
    out = []
    sohs, cs = ((0.95, 0.85, 0.75), (1.5, 2.5)) if val else ((1.0, 0.9, 0.8), (1.0, 2.0, 3.0))
    for soh in sohs:
        for c in cs:
            for k in (1.0,):
                d = distance_for(soh, c, k)
                out.append(Scenario('aged_full', f'soh{soh:.2f}_c{c:g}_k{k:g}', d, soh, 1.0, c,
                                    tags={'soh': soh, 'c': c, 'k': k, 'distance_m': d}))
    return out


def _job(a):
    k, names, n, val, extra = a
    sc = suite(val)[k]
    return [_episode(nm, sc, k, i, VAL_SEED if val else BASE_SEED, extra) for nm in names for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument('--out', default=os.path.join(EVAL_CONFIG['log_dir'], 'tase_p0_fixed', 'aged_full'))
    ap.add_argument('--val', action='store_true', help='disjoint validation grid and seeds')
    ap.add_argument('--policies', nargs='+', default=POLICIES)
    ap.add_argument('--set', nargs='+', default=[], metavar='KEY=VAL', help='config overrides')
    a = ap.parse_args()
    extra = {kv.split('=', 1)[0]: float(kv.split('=', 1)[1]) for kv in a.set}
    S = suite(a.val)
    for s in S:
        print(s.name, s.distance_m)
    with Pool(a.workers) as p:
        rows = [r for rr in p.map(_job, [(k, [nm], a.episodes, a.val, extra) for k in range(len(S)) for nm in a.policies]) for r in rr]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'raw.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(len(rows), 'episodes ->', a.out)


if __name__ == '__main__':
    main()
