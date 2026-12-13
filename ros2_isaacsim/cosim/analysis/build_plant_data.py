"""Build the data files of the optional independent plant variants (cosim/data/).

Every file records its source and processing. Nothing here is fitted to, or tuned
against, the controller models.

  lipo_pack_ocv.json       battery.backend = lipo_ocv_ecm
      Pseudo-OCV(SOC) = mean of the 1C charge and discharge curves (as in
      battery_model/fit_pulse_rc.cycle_data) of the HELD-OUT LiPo cells 3 and 5
      (cell 4 has no EIS charge/discharge records). The resistance/RC fit that the
      default ECM uses came from cells 1 and 2, the controller OCV (_voc) from a
      screenshot discharge curve of another battery, so this OCV shares no data with
      the controller model. Cell SOH = capacity of the cycle / first-cycle capacity.
      Pack = 4S (V_nom 14.8 V / 3.7 V); table OCV_pack(SOC, SOH) on a SOC grid of
      0.005 and SOH nodes 1.00 .. 0.70, each node = mean over the cells of the
      SOH-interpolated cycle curves (cells only where their cycles cover the node).
  throughput_table.csv     computing.throughput = table
      Copy of figures/data/throughput_high_complexity.csv (digitised from the paper
      figure, +-0.1 batch/s). The SAME data the fitted throughput model was fitted to:
      a different model form, not independent data.
  lipo_ah_fade.json        independent degradation evaluator
      SOH = exp(-k N_efc) per equivalent full cycle, k from Capacity_std of the
      held-out cells 3-5 (k per stress cycle / median stress-cycle DoD). The Xu model
      of the evaluation and of DA-Lag-RLS uses k_eff of cells 1-2.

    python cosim/analysis/build_plant_data.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COSIM = HERE.parent
DARO = COSIM.parents[1]
OUT = COSIM / 'data'
sys.path.insert(0, str(DARO / 'battery_model'))
import fit_pulse_rc as fpr          # noqa: E402
import parameter_fitting as pf      # noqa: E402

CELLS_OCV = (3, 4, 5)
CELLS_FADE = (3, 4, 5)
N_SERIES = 4
SOH_NODES = np.round(np.arange(1.0, 0.699, -0.05), 2)
SOC_GRID = np.linspace(0.0, 1.0, 201)


def build_ocv():
    per_cell = {}
    for cell in CELLS_OCV:
        rows, q0 = [], None
        for c in fpr.cycles(cell):
            try:
                cyc = fpr.cycle_data(cell, c)
            except (OSError, ValueError):
                continue
            q0 = q0 or cyc['q']
            rows.append((cyc['q'] / q0, np.interp(SOC_GRID, cyc['grid'], cyc['ocv'])))
        if rows:
            rows.sort(key=lambda r: -r[0])
            per_cell[cell] = rows
    table, used = [], []
    for s in SOH_NODES:
        curves, cells = [], []
        for cell, rows in per_cell.items():
            sohs = np.array([r[0] for r in rows])
            if not (sohs.min() - 1e-9 <= s <= sohs.max() + 1e-9):
                continue
            # SOH is not strictly monotone over cycles: interpolate on the SOH-sorted cycles
            order = np.argsort(sohs)
            sv, cv = sohs[order], np.array([rows[i][1] for i in order])
            k = int(np.clip(np.searchsorted(sv, s), 1, len(sv) - 1))
            w = 0.0 if sv[k] == sv[k - 1] else (s - sv[k - 1]) / (sv[k] - sv[k - 1])
            curves.append((1 - w) * cv[k - 1] + w * cv[k])
            cells.append(cell)
        if not curves:
            raise RuntimeError(f'no cell covers SOH {s}')
        table.append((N_SERIES * np.mean(curves, axis=0)).round(4).tolist())
        used.append(cells)
    spread = {}
    for cell, rows in per_cell.items():
        spread[cell] = dict(n_cycles=len(rows), soh_min=round(min(r[0] for r in rows), 4),
                            ocv_mid_pack_v=round(N_SERIES * float(np.interp(0.5, SOC_GRID, rows[0][1])), 4))
    return dict(
        source='battery_model/LiPo_dataset LiPO_{3,5}/EIS_Charge_discharge (0_c_1_stddischarge, '
               '0_c_2_stdcharge); pseudo-OCV = mean of 1C charge and discharge curves '
               '(fit_pulse_rc.cycle_data); held-out cells (not used by any controller model)',
        caveats=['pseudo-OCV of 1C curves, not a rested OCV (hysteresis and polarisation '
                 'averaged, not removed)',
                 '~1 Ah LiPo cells scaled to the 4S pack by voltage only; the actual pack '
                 'cells were not measured',
                 'room temperature, no temperature dependence'],
        n_series=N_SERIES, soc_grid=SOC_GRID.round(4).tolist(), soh_nodes=SOH_NODES.tolist(),
        cells_per_node=used, ocv_pack_v=table, cells=spread)


def build_fade():
    root = fpr.DATA
    tr = pf.capacity_traces(root, list(CELLS_FADE))
    proto = pf.stress_protocol(root, list(CELLS_FADE))
    dod = proto['dod_median']
    per = {str(c): float(pf.fit_effective_fade({c: tr[c]})) / dod for c in tr}
    pooled = float(pf.fit_effective_fade(tr)) / dod
    return dict(
        model='SOH(N_efc) = SOH0 exp(-k N_efc), N_efc = discharged Ah / (Q_n SOH)',
        source='battery_model/LiPo_dataset LiPO_{3,4,5}/Capacity/Capacity_std.csv '
               '(held-out cells; Xu k_cyc of the evaluation/DA controller uses cells 1-2)',
        k_per_efc=pooled, k_per_efc_cells=per, stress_cycle_dod_median=dod,
        caveats=['dataset protocol (CC-CV 4.2 V, 3 A charge, room temperature); no SOC/DoD/'
                 'temperature/C-rate dependence identified',
                 'equivalent-full-cycle scaling by the stress DoD is an assumption',
                 'evaluates relative ordering only; absolute fade per mission is tiny and '
                 'not validated at the mission profile'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ocv = build_ocv()
    (OUT / 'lipo_pack_ocv.json').write_text(json.dumps(ocv))
    src = DARO / 'paper' / 'figures' / 'data' / 'throughput_high_complexity.csv'
    if not src.exists():
        src = DARO.parent.parent / 'Gitlab' / 'daro_backup' / 'figures' / 'data' / src.name
    shutil.copyfile(src, OUT / 'throughput_table.csv')
    fade = build_fade()
    (OUT / 'lipo_ah_fade.json').write_text(json.dumps(fade, indent=1))
    print('OCV nodes', ocv['soh_nodes'], 'cells', ocv['cells_per_node'])
    print('OCV pack SOH=1: SOC 0/0.5/1 =', [ocv['ocv_pack_v'][0][i] for i in (0, 100, 200)])
    print('fade k/efc pooled', fade['k_per_efc'], fade['k_per_efc_cells'])


if __name__ == '__main__':
    main()
