"""Independent capacity-fade evaluator: charge-throughput fade fitted on LiPo cells 3-5.

The degradation-aware controller (methods/degradation_aware.py) and the default evaluation
metric (evaluation/metrics.xu_mission_fd) share the Xu model, whose scale k_cyc comes from
the capacity fade of cells 1-2 (parameter_fitting.py). This evaluator shares neither the
model structure nor the cells with it:

    SOH(N_efc) = SOH0 exp(-k N_efc),   N_efc = discharged Ah / (Q_n SOH)

k per equivalent full cycle = (effective fade per stress cycle of cells 3-5, fitted as in
parameter_fitting.fit_effective_fade) / (median DoD of a stress cycle). There is no SOC,
DoD, temperature or C-rate dependence: it charges every method for the charge it moves
and nothing else, so it can only confirm or contradict the ordering obtained with Xu.

    python battery_model/fit_ah_fade.py   -> battery_model/params/ah_fade_independent.json
"""

from __future__ import annotations

import json
from pathlib import Path

import parameter_fitting as pf

HERE = Path(__file__).resolve().parent
DATA = HERE / 'LiPo_dataset'
OUT = HERE / 'params' / 'ah_fade_independent.json'
CELLS = (3, 4, 5)


def main():
    traces = pf.capacity_traces(DATA, list(CELLS))
    proto = pf.stress_protocol(DATA, list(CELLS))
    dod = float(proto['dod_median'])
    per_cell = {str(c): float(pf.fit_effective_fade({c: traces[c]})) / dod for c in traces}
    pooled = float(pf.fit_effective_fade(traces)) / dod
    out = dict(
        model='SOH(N_efc) = SOH0 exp(-k N_efc), N_efc = discharged Ah / (Q_n SOH)',
        cells=list(CELLS),
        source='battery_model/LiPo_dataset/LiPO_{3,4,5}/Capacity (Capacity_std + Capacity_stress); '
               'the Xu k_cyc of the controller and of the default metric uses cells 1-2',
        k_per_efc=pooled, k_per_efc_cells=per_cell, stress_cycle_dod_median=dod,
        caveats=['dataset protocol (CC-CV 4.2 V, 3 A, room temperature); no SOC, DoD, '
                 'temperature or C-rate dependence identified',
                 'scaling to equivalent full cycles by the stress-cycle DoD is an assumption',
                 'for the relative ordering of methods only; the absolute fade per mission is '
                 'not validated at the mission profile'])
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(f'k per EFC: pooled {pooled:.3e}, cells {per_cell} -> {OUT.relative_to(HERE.parent)}')


if __name__ == '__main__':
    main()
