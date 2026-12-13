"""Orin NX computing plant tables, controller nominal re-fit and independent validation.

Input: raw profiling CSVs of orin/profile_orin.py (logs/orin_profiling/raw/), one row per
(recording, segment, frequency, repeat, mode). Recordings are split by scene seed:

  plant calibration       *_s7_sub (low/medium/high) + k1_extreme   -> cosim/data/orin_app_op_<map>.json
  controller calibration  *_s8_sub                                  -> envs/orin_nx_nominal.json
  independent validation  *_s9_sub                                  -> logs/orin_profiling/validation.*

Per (recording, segment, frequency): median over the repeats (spread reported).
  q_op  capacity throughput [batch/s]     (capacity mode)
  p_in  VDD_IN power [W] at 25 batch/s    (paced mode)
  util  system CPU utilisation            (paced mode)
  lat   mean latency [s] at 25 batch/s    (paced mode)

Controller nominal (functional forms of envs.robot_env unchanged): THR_A..THR_R by least
squares on q_op with the controller's own load variable s = v c_hat / 3, c_hat =
events_complexity(v, N) (its event-table inversion), at the controller's DVFS frequencies
(level 10 = 2.0352 GHz, run at 1.984 GHz on the Orin); COMP_P0_W, COMP_K_U_W_PER_GHZ by linear
least squares on p_in with W = min(q_s N / C, f), C and k_dyn unchanged.

    python cosim/analysis/orin_tables.py [--raw logs/orin_profiling/raw] [--mapping cpu]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DARO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DARO))
import envs.robot_env as re_  # noqa: E402
from envs.robot_env import CPU_FREQ_GHZ, RobotParams, events_complexity  # noqa: E402

QREF = 25.0
MERGE_DN = 1500.0
SETS = {'plant': ('_s7_sub', 'k1_extreme'), 'controller': ('_s8_sub',), 'validation': ('_s9_sub',)}


def level_ghz(khz):
    """Controller's DVFS frequency for an Orin setting (1.984 GHz = the top level 2.0352)."""
    k = np.asarray(khz, float)
    out = k / 1e6
    return np.where(k >= 1984000, CPU_FREQ_GHZ[-1], out)


def load(raw: Path, mapping: str) -> pd.DataFrame:
    frames = []
    for f in sorted(raw.glob(f'{mapping}_*.csv')):
        d = pd.read_csv(f)
        if d.empty:
            continue
        d['file'] = f.name
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d['rec'] = d.recording.str.replace('.bin', '', regex=False)
    d['set'] = d.rec.map(lambda r: next((k for k, v in SETS.items() if any(s in r for s in v)), 'other'))
    return d


def aggregate(d: pd.DataFrame) -> pd.DataFrame:
    key = ['set', 'rec', 'first', 'set_khz']
    cap = d[d['mode'] == 'capacity'].groupby(key).agg(
        n=('ev_mean', 'first'), n_p95=('ev_p95', 'first'), v=('speed_mean', 'first'),
        q_op=('throughput_bps', 'median'), q_op_min=('throughput_bps', 'min'), q_op_max=('throughput_bps', 'max'),
        q_reps=('throughput_bps', 'size'), f_min_cap=('f_min_khz', 'min'), cool_cap=('cool_state_max', 'max'),
        t_max_cap=('t_cpu_max_c', 'max'))
    pac = d[d['mode'] == 'paced'].groupby(key).agg(
        p_in=('p_in_w', 'median'), p_in_min=('p_in_w', 'min'), p_in_max=('p_in_w', 'max'),
        p_cpu=('p_cpu_gpu_cv_w', 'median'), util=('cpu_util_sys', 'median'), util_proc=('cpu_util_proc', 'median'),
        lat=('latency_mean_s', 'median'), lat_max=('latency_max_s', 'max'), served=('on_time', 'median'),
        p_reps=('p_in_w', 'size'), f_min_pac=('f_min_khz', 'min'), cool_pac=('cool_state_max', 'max'),
        t_max_pac=('t_cpu_max_c', 'max'), idle_p=('idle_p_in_w', 'first'))
    return cap.join(pac, how='outer').reset_index()


def build_table(a: pd.DataFrame, mapping: str, out: Path):
    nodes = {}
    for khz, g in a.groupby('set_khz'):
        g = g.dropna(subset=['q_op', 'p_in']).sort_values('n')
        if g.empty:
            continue
        groups, cur = [], [g.iloc[0]]
        for _, r in g.iloc[1:].iterrows():
            if r.n - cur[-1].n < MERGE_DN:
                cur.append(r)
            else:
                groups.append(cur)
                cur = [r]
        groups.append(cur)
        agg = [{m: float(np.mean([r[c] for r in grp])) for m, c in
                (('n', 'n'), ('q_op', 'q_op'), ('p_in_w', 'p_in'), ('util', 'util'), ('lat_s', 'lat'))}
               for grp in groups]
        nodes[str(int(khz))] = {m: [x[m] for x in agg] for m in ('n', 'q_op', 'p_in_w', 'util', 'lat_s')}
        nodes[str(int(khz))]['sources'] = [sorted({f'{r.rec}:{int(r["first"])}' for r in grp}) for grp in groups]
    payload = dict(platform='Jetson Orin NX 16GB, JetPack 6.2.1 (L4T R36.4.7), MAXN', application='APP-OP',
                   mapping=mapping, recordings=sorted(a.rec.unique().tolist()),
                   description='measured; median of the repeats per (recording, segment, frequency); '
                               f'nodes closer than {MERGE_DN:.0f} events merged; no extrapolation',
                   n_range=[float(a.n.min()), float(a.n.max())], nodes=nodes)
    out.write_text(json.dumps(payload, indent=1))
    return payload


def controller_features(a: pd.DataFrame):
    v = np.maximum(a.v.fillna(0.0).values, 0.0)
    c = np.array([events_complexity(float(vi), float(ni)) or 1.0 for vi, ni in zip(v, a.n.values)])
    return v, c, v * c / re_.THR_C_REF, level_ghz(a.set_khz.values)


def fit_controller(a: pd.DataFrame, out: Path):
    a = a.dropna(subset=['q_op', 'p_in'])
    v, c, s, f = controller_features(a)
    q = a.q_op.values
    x0 = np.array([re_.THR_A, re_.THR_B, re_.THR_P, re_.THR_G, re_.THR_D, re_.THR_R])

    def model(x, s, f):
        A, B, P, G, D, R = x
        df = np.minimum(f, re_.THR_F_REF) - re_.THR_F_REF
        return A - B * np.maximum(s, 0) ** P + (G + D * np.maximum(s, 0) ** R) * df
    sol = least_squares(lambda x: model(x, s, f) - q, x0, bounds=([0, 0, 0.5, 0, 0, 0.5], [200, 100, 8, 100, 100, 8]))
    thr = dict(zip(('THR_A', 'THR_B', 'THR_P', 'THR_G', 'THR_D', 'THR_R'), map(float, sol.x)))
    # power: P = P0 + K_U W + k_dyn (f/2)^3, W = min(q_s N / C, f)
    rp = RobotParams()
    q_fit = np.maximum(re_.THR_MIN, model(sol.x, s, f))
    w = np.minimum(np.minimum(QREF, q_fit) * a.n.values / re_.EVENT_CAP_PER_GHZ, f)
    y = a.p_in.values - rp.compute_dynamic_w * (f / 2.0) ** 3
    X = np.column_stack([np.ones_like(w), w])
    (p0, ku), *_ = np.linalg.lstsq(X, y, rcond=None)
    params = dict(thr, COMP_P0_W=float(p0), COMP_K_U_W_PER_GHZ=float(ku))
    res_q = model(sol.x, s, f) - q
    res_p = X @ np.array([p0, ku]) + rp.compute_dynamic_w * (f / 2.0) ** 3 - a.p_in.values
    payload = dict(platform='Jetson Orin NX (APP-OP, CPU mapping)', recordings=sorted(a.rec.unique().tolist()),
                   description='controllers\' analytical computing model re-fitted to the controller-'
                               'calibration recordings (seed 8); forms of envs.robot_env unchanged; '
                               'k_dyn and C kept', params=params,
                   fit=dict(n=int(len(a)), q_rmse=float(np.sqrt(np.mean(res_q ** 2))),
                            p_rmse_w=float(np.sqrt(np.mean(res_p ** 2)))),
                   tx2_params={k: float(re_._PLATFORM_TX2[k]) for k in re_._PLATFORM_KEYS})
    out.write_text(json.dumps(payload, indent=1))
    return payload


def validate(val: pd.DataFrame, table_path: Path, ctrl_path: Path, out_dir: Path, mapping: str):
    from cosim.orin_compute import OrinTable
    tab = OrinTable(table_path)
    val = val.dropna(subset=['q_op', 'p_in']).copy()
    pl = [tab(n, k) for n, k in zip(val.n, val.set_khz)]
    for m, c in (('q_op', 'q_plant'), ('p_in_w', 'p_plant'), ('util', 'u_plant'), ('lat_s', 'lat_plant')):
        val[c] = [x[m] for x in pl]
    val['plant_n_beyond'] = [x['n_beyond_measured'] for x in pl]
    v, c, s, f = controller_features(val)
    rp = RobotParams()
    for name in ('tx2', 'orin_nx'):
        re_.set_platform_nominal(name, ctrl_path if name == 'orin_nx' else None)
        q = np.array([re_.compute_throughput(vi, fi, ci) for vi, fi, ci in zip(v, f, c)])
        qs = np.minimum(QREF, q)
        w = np.minimum(qs * val.n.values / re_.EVENT_CAP_PER_GHZ, f)
        val[f'q_ctrl_{name}'] = q
        val[f'p_ctrl_{name}'] = re_.COMP_P0_W + re_.COMP_K_U_W_PER_GHZ * w + rp.compute_dynamic_w * (f / 2) ** 3
        val[f'u_ctrl_{name}'] = w / f
    re_.set_platform_nominal('tx2')

    def err(pred, meas):
        e = np.asarray(pred) - np.asarray(meas)
        return dict(mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)),
                    max_abs=float(np.max(np.abs(e))))

    def qos(pred, meas):
        pf, mf = np.asarray(pred) >= QREF, np.asarray(meas) >= QREF
        return dict(n=int(len(pf)), actual_infeasible=int((~mf).sum()), misclassified=int((pf != mf).sum()),
                    false_feasible=int((pf & ~mf).sum()), false_infeasible=int((~pf & mf).sum()),
                    error_rate=float(np.mean(pf != mf)))
    res = {'plant (s7 table)': dict(q=err(val.q_plant, val.q_op), p=err(val.p_plant, val.p_in),
                                    u=err(val.u_plant, val.util), qos=qos(val.q_plant, val.q_op),
                                    n_beyond_measured=int(val.plant_n_beyond.sum()))}
    for name, lab in (('orin_nx', 'controller, Orin nominal (s8 fit)'), ('tx2', 'controller, TX2 nominal (old)')):
        res[lab] = dict(q=err(val[f'q_ctrl_{name}'], val.q_op), p=err(val[f'p_ctrl_{name}'], val.p_in),
                        u=err(val[f'u_ctrl_{name}'], val.util), qos=qos(val[f'q_ctrl_{name}'], val.q_op))
    out_dir.mkdir(parents=True, exist_ok=True)
    val.to_csv(out_dir / f'validation_points_{mapping}.csv', index=False, float_format='%.5g')
    (out_dir / f'validation_{mapping}.json').write_text(json.dumps(res, indent=1))
    return res, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(DARO / 'logs' / 'orin_profiling' / 'raw'))
    ap.add_argument('--mapping', default='cpu')
    ap.add_argument('--out', default=str(DARO / 'logs' / 'orin_profiling'))
    a = ap.parse_args()
    d = load(Path(a.raw), a.mapping)
    agg = aggregate(d)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / f'aggregate_{a.mapping}.csv', index=False, float_format='%.5g')
    table_path = ROOT / 'cosim' / 'data' / f'orin_app_op_{a.mapping}.json'
    build_table(agg[agg.set == 'plant'], a.mapping, table_path)
    print('plant table ->', table_path.relative_to(DARO))
    lines = [f'# Orin NX APP-OP profiling summary ({a.mapping} mapping, auto-generated)', '',
             f'rows: {len(d)}; points (recording x segment x frequency): {len(agg)} '
             f'({", ".join(f"{k} {v}" for k, v in agg.set.value_counts().items())})', '',
             'Repeatability (max-min over repeats / median): q_op %.2f %% (p95), P %.2f %% (p95)' % (
                 100 * np.nanpercentile((agg.q_op_max - agg.q_op_min) / agg.q_op, 95),
                 100 * np.nanpercentile((agg.p_in_max - agg.p_in_min) / agg.p_in, 95)),
             'Thermal: CPU temperature max %.1f C; cpufreq cooling state max %d; min observed frequency / set: %.3f'
             % (np.nanmax(agg[['t_max_cap', 't_max_pac']].values), int(np.nanmax(agg[['cool_cap', 'cool_pac']].values)),
                np.nanmin(np.minimum(agg.f_min_cap, agg.f_min_pac) / agg.set_khz)), '']
    if a.mapping == 'cpu' and (agg.set == 'controller').any():
        ctrl_path = DARO / 'envs' / 'orin_nx_nominal.json'
        cp = fit_controller(agg[agg.set == 'controller'], ctrl_path)
        print('controller nominal ->', ctrl_path.relative_to(DARO), cp['fit'])
        lines += ['Controller nominal fit (s8): n=%d, q RMSE %.2f batch/s, P RMSE %.3f W' % (
            cp['fit']['n'], cp['fit']['q_rmse'], cp['fit']['p_rmse_w']), '']
        if (agg.set == 'validation').any():
            res, _ = validate(agg[agg.set == 'validation'], table_path, ctrl_path, out, a.mapping)
            lines += ['## Independent validation (s9)', '',
                      '| model | q MAE / RMSE / bias [batch/s] | P MAE / RMSE / bias [W] | util MAE | QoS misclassified | '
                      'false feasible (q<25 predicted >=25) | actual infeasible |', '|---|---|---|---|---|---|---|']
            for k, r in res.items():
                lines.append('| %s | %.2f / %.2f / %+.2f | %.3f / %.3f / %+.3f | %.3f | %d / %d | %d | %d |' % (
                    k, r['q']['mae'], r['q']['rmse'], r['q']['bias'], r['p']['mae'], r['p']['rmse'], r['p']['bias'],
                    r['u']['mae'], r['qos']['misclassified'], r['qos']['n'], r['qos']['false_feasible'],
                    r['qos']['actual_infeasible']))
    (out / f'summary_{a.mapping}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
