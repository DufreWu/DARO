"""T-ASE P0-G: robustness of the on-line SOH estimator (methods/soh_estimator.py).

Estimator of BA-EPD+SOH / DARO on a 5 km mission at c = 2, true SOH in {1, 0.9, 0.8} (and 0.65,
0.7 for the grid floor), full charge or tight charge (benchmark-like low SOC0), 4 seeds, under:
default realism; BMS initial-SOC error +-2 %; 3x voltage noise; R0 x 1.3 with OCV offset
+-20 mV; no realism. Reports the final estimate error and the convergence time (|err| stays
<= 0.02). The estimator sees only BMS SOC, terminal voltage and current.

    python -m evaluation.soh_robustness [workers] [out_dir]   (default logs/tase_p0_fixed/soh_estimator)
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import envs  # noqa
import numpy as np
from multiprocessing import Pool
from envs.test_env import EVAL_CONFIG, make_robot
from envs.scenarios import Scenario, make_env
from envs.robot_env import tight_soc_init
from methods.baselines import BAEPDSohEstimate

BMS = dict(EVAL_CONFIG, battery_obs='bms', battery_realism=True)

CONDS = {
  'i_default':        dict(cfg={}, soc_err=0.0, cell=None),
  'ii_soc0+2%':       dict(cfg={}, soc_err=0.02, cell=None),
  'ii_soc0-2%':       dict(cfg={}, soc_err=-0.02, cell=None),
  'iii_3x_vnoise':    dict(cfg={'meas_voltage_noise_v': 0.045}, soc_err=0.0, cell=None),
  'iv_R0x1.3_ocv+20mV': dict(cfg={}, soc_err=0.0, cell=dict(r0_scale=1.3, ocv_offset_v=0.02, aging_shape=1.0)),
  'iv_R0x1.3_ocv-20mV': dict(cfg={}, soc_err=0.0, cell=dict(r0_scale=1.3, ocv_offset_v=-0.02, aging_shape=1.0)),
  'v_noRealism':      dict(cfg={'battery_realism': False}, soc_err=0.0, cell=None),
}

def job(a):
    cond, soh, soc_mode, seed = a
    C = CONDS[cond]
    cfg = dict(BMS, **C['cfg'])
    c = 2.0
    soc0 = 1.0 if soc_mode == 'full' else tight_soc_init({}, min(soh,1.0), c, 5000.0, 1.0)
    sc = Scenario('x', 'x', 5000.0, soh, soc0, c)
    env = make_env(cfg, sc)
    pol = BAEPDSohEstimate(make_robot(cfg), cfg)
    pol.attach_sensors(env, seed)
    opts = sc.options()
    if C['cell'] is not None:
        opts = dict(opts, cell=C['cell'])
    obs, _ = env.reset(seed=1000 + seed, options=opts)
    pol.reset()
    tr, done = [], False
    while not done:
        o = np.array(obs, dtype=np.float32); o[2] = np.clip(o[2] + C['soc_err'], 0, 1)
        obs, _, te, tru, info = env.step(pol.select_action(o))
        tr.append(pol.soh_hat); done = te or tru
    est = np.array(tr); err = np.abs(est - soh)
    bad = np.nonzero(err > 0.02)[0]
    conv = (bad[-1] + 2) if len(bad) else 1
    return dict(cond=cond, soh=soh, soc=soc_mode, seed=seed, err_end=float(est[-1]-soh),
                t_conv=float(conv) if conv <= len(est) else float('nan'), T=len(est),
                soc_end=float(env.battery.soc), soc0=soc0, completed=bool(info['completed']),
                err_300=float(est[min(299,len(est)-1)]-soh))

if __name__ == '__main__':
    jobs = [(cn, h, m, s) for cn in CONDS for h in (1.0, 0.9, 0.8) for m in ('full', 'tight') for s in range(4)]
    jobs += [('i_default', h, m, s) for h in (0.65, 0.7) for m in ('full','tight') for s in range(4)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as p:
        rows = p.map(job, jobs)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'logs' / 'tase_p0_fixed' / 'soh_estimator'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'rows.json').write_text(json.dumps(rows))
    L = ['| condition | SOC0 | true SOH | final error mean [min, max] | converged | median t_conv [s] |',
         '|---|---|---|---|---|---|']
    keys = sorted({(r['cond'], r['soc'], r['soh']) for r in rows})
    for c, m, h in keys:
        rr = [r for r in rows if (r['cond'], r['soc'], r['soh']) == (c, m, h)]
        e = np.array([r['err_end'] for r in rr]); t = np.array([r['t_conv'] for r in rr])
        ok = np.isfinite(t)
        L.append(f"| {c} | {m} | {h} | {e.mean():+.3f} [{e.min():+.3f}, {e.max():+.3f}] | "
                 f"{ok.sum()}/{len(rr)} | {np.median(t[ok]) if ok.any() else float('nan'):.0f} |")
    (out / 'report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
