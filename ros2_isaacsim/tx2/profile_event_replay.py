#!/usr/bin/env python3
"""Offline event-replay profiling of the perception applications on the Jetson TX2.

Replays recorded event streams (EVIS HDF5 from the co-simulation, or the NPZ exported
from it) through the applications at every DVFS level and MEASURES, per segment of
batches: throughput (batches / busy time), CPU utilisation (/proc/stat), and board power
(INA3221 VDD_IN). No closed loop, no network, no Isaac Sim: the TX2 only reads files.
The output is the raw data for a measured plant lookup table (power, utilisation,
APP-DT / APP-OP throughput versus events per batch and CPU frequency) that is
independent of the controllers' fitted models.

Python 3.6 / numpy only on the TX2 (h5py optional: convert on the PC with --export).

    # PC: HDF5 (event_camera.save_events_h5: true in the cosim config) -> NPZ, with the
    #     per-batch speed of the run (batches.csv) attached
    python3 profile_event_replay.py --export run/events.h5 --batches-csv run/batches.csv \
        --out run/events_replay.npz
    # TX2 (root for DVFS and INA3221):
    sudo python3 profile_event_replay.py --input events_replay.npz \
        --app APP-DT=my_apps:AppDT --app APP-OP=my_apps:AppOP \
        --levels all --mode capacity --segment-batches 250 --repeat 3 --out profile.csv
    # off-device test of the script only (no DVFS, power NaN, rows flagged dry_run=1):
    python3 profile_event_replay.py --input events_replay.npz --dry-run --levels 10

Modes
  capacity  every application processes the segment back to back in its own process
            (applications concurrently, as on the robot): throughput = batches / busy time
            = the processing capacity (as in the throughput model q(v, f, c));
  paced     batches are released at 1 / batch_dt (real time, 25 batch/s): served rate,
            utilisation and power at the actual input rate (dropping the oldest batch
            when an application falls behind, queue depth --queue).
The idle power of every level is measured before its segments (--idle-s).

Nothing in this script produces numbers without the hardware: with --dry-run the power
column is NaN and DVFS is not applied; the timing columns then describe the PC.
"""

from __future__ import print_function

import argparse
import csv
import importlib
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'apps'))
from tx2_platform import CpuDvfs, Ina3221, PowerSampler, DARO_CPU_KHZ  # noqa: E402

EV_DTYPE = np.dtype([('t', '<f4'), ('x', '<u2'), ('y', '<u2'), ('p', 'i1')])


# --- input ------------------------------------------------------------------------------
def export_npz(h5_path, batches_csv, out, batch_dt):
    import h5py
    with h5py.File(h5_path, 'r') as f:
        g = f['front_camera']
        t = np.asarray(g['t'], float)
        x, y, p = np.asarray(g['x']), np.asarray(g['y']), np.asarray(g['p'])
        w, h = int(g.attrs['width']), int(g.attrs['height'])
    starts, speeds = None, None
    if batches_csv:
        rows = list(csv.DictReader(open(batches_csv)))
        starts = np.array([float(r['t_start']) for r in rows])
        speeds = np.array([float(r.get('speed_mps') or 'nan') for r in rows])
    np.savez_compressed(out, t=t, x=x, y=y, p=p, width=w, height=h, batch_dt=batch_dt,
                        batch_start=starts if starts is not None else np.zeros(0),
                        batch_speed=speeds if speeds is not None else np.zeros(0),
                        source=str(h5_path))
    print('exported %d events (%d batches listed) -> %s' % (t.size, 0 if starts is None else starts.size, out))


def load_batches(path, batch_dt):
    if path.endswith('.h5'):
        import h5py
        with h5py.File(path, 'r') as f:
            g = f['front_camera']
            d = dict(t=np.asarray(g['t'], float), x=np.asarray(g['x']), y=np.asarray(g['y']),
                     p=np.asarray(g['p']), width=int(g.attrs['width']), height=int(g.attrs['height']),
                     batch_start=np.zeros(0), batch_speed=np.zeros(0))
    else:
        z = np.load(path, allow_pickle=False)
        d = {k: z[k] for k in z.files}
        batch_dt = float(d.get('batch_dt', batch_dt))
    t = d['t']
    starts = d['batch_start'] if d['batch_start'].size else \
        (t[0] + batch_dt * np.arange(int(np.floor((t[-1] - t[0]) / batch_dt)) + 1) if t.size else np.zeros(0))
    speeds = d['batch_speed'] if d['batch_speed'].size == starts.size else np.full(starts.size, np.nan)
    idx = np.searchsorted(t, np.concatenate([starts, [starts[-1] + batch_dt]]) - 1e-9) if starts.size else []
    batches = []
    for k in range(len(starts)):
        a, b = idx[k], idx[k + 1]
        ev = np.empty(b - a, EV_DTYPE)
        ev['t'] = t[a:b] - starts[k]
        ev['x'], ev['y'], ev['p'] = d['x'][a:b], d['y'][a:b], d['p'][a:b]
        batches.append((ev, float(starts[k]), float(speeds[k])))
    return batches, int(d['width']), int(d['height']), batch_dt


# --- measurement helpers ----------------------------------------------------------------
def cpu_times():
    with open('/proc/stat') as f:
        v = [float(x) for x in f.readline().split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0.0)
    return sum(v), idle


def util_between(a, b):
    dt, di = b[0] - a[0], b[1] - a[1]
    return (1.0 - di / dt) if dt > 0 else float('nan')


def _load_class(spec):
    module_name, cls_name = spec.split(':')
    return getattr(importlib.import_module(module_name), cls_name)


def capacity_worker(spec, width, height, batches, batch_dt, out_q, start_evt):
    sys.path.insert(0, os.path.join(HERE, 'apps'))
    app = _load_class(spec)(width, height)
    if batches:                                  # warm-up on the first batch (not timed)
        app.process(batches[0][0], 0.0, batch_dt)
    start_evt.wait()
    busy = 0.0
    for ev, _t0, _v in batches:
        t0 = time.perf_counter()
        app.process(ev, 0.0, batch_dt)
        busy += time.perf_counter() - t0
    out_q.put((spec, len(batches), busy))


def paced_worker(spec, width, height, q, out_q, batch_dt):
    sys.path.insert(0, os.path.join(HERE, 'apps'))
    app = _load_class(spec)(width, height)
    n, busy = 0, 0.0
    while True:
        item = q.get()
        if item is None:
            break
        t0 = time.perf_counter()
        app.process(item, 0.0, batch_dt)
        busy += time.perf_counter() - t0
        n += 1
    out_q.put((spec, n, busy))


def run_segment(apps, seg, width, height, batch_dt, mode, queue_depth, sampler):
    out_q = mp.Queue()
    if sampler is not None:
        sampler.window_mean()
    c0, w0 = cpu_times(), time.time()
    if mode == 'capacity':
        go = mp.Event()
        procs = [mp.Process(target=capacity_worker, args=(spec, width, height, seg, batch_dt, out_q, go))
                 for _n, spec in apps]
        for p in procs:
            p.start()
        time.sleep(0.5)                          # workers loaded and warmed up
        if sampler is not None:
            sampler.window_mean()
        c0, w0 = cpu_times(), time.time()
        go.set()
        res = [out_q.get() for _ in procs]
        for p in procs:
            p.join()
        dropped = {spec: 0 for _n, spec in apps}
    else:
        qs = [mp.Queue(maxsize=queue_depth) for _ in apps]
        procs = [mp.Process(target=paced_worker, args=(spec, width, height, q, out_q, batch_dt))
                 for (_n, spec), q in zip(apps, qs)]
        for p in procs:
            p.start()
        time.sleep(0.5)
        if sampler is not None:
            sampler.window_mean()
        c0, w0 = cpu_times(), time.time()
        dropped = {spec: 0 for _n, spec in apps}
        t_next = time.time()
        for ev, _t0, _v in seg:
            for (_n, spec), q in zip(apps, qs):
                try:
                    q.put_nowait(ev)
                except Exception:               # queue full: drop the oldest, keep the newest
                    try:
                        q.get_nowait()
                    except Exception:
                        pass
                    dropped[spec] += 1
                    q.put_nowait(ev)
            t_next += batch_dt
            time.sleep(max(0.0, t_next - time.time()))
        for q in qs:
            q.put(None)
        res = [out_q.get() for _ in procs]
        for p in procs:
            p.join()
    wall = time.time() - w0
    util = util_between(c0, cpu_times())
    power = sampler.window_mean() if sampler is not None else float('nan')
    return {spec: (n, busy) for spec, n, busy in res}, dropped, wall, util, power


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--export', help='HDF5 to convert to NPZ (PC side)')
    ap.add_argument('--batches-csv', help='cosim batches.csv of the run (batch starts and speed)')
    ap.add_argument('--input', action='append', default=[], help='NPZ/HDF5 event recordings')
    ap.add_argument('--app', action='append', default=[],
                    help='NAME=module:Class (default: the PLACEHOLDER reference apps)')
    ap.add_argument('--levels', default='all', help="'all' or comma list of DVFS level indices 0..10")
    ap.add_argument('--mode', choices=('capacity', 'paced'), default='capacity')
    ap.add_argument('--segment-batches', type=int, default=250)
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--batch-dt', type=float, default=0.04)
    ap.add_argument('--queue', type=int, default=2)
    ap.add_argument('--idle-s', type=float, default=5.0)
    ap.add_argument('--settle-s', type=float, default=2.0, help='wait after a DVFS change')
    ap.add_argument('--rail', default='VDD_IN')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default='profile_event_replay.csv')
    a = ap.parse_args()

    if a.export:
        export_npz(a.export, a.batches_csv, a.out, a.batch_dt)
        return
    if not a.input:
        ap.error('--input required')
    apps = [s.split('=', 1) for s in (a.app or ['APP-DT=reference_apps:RefDetect',
                                                 'APP-OP=reference_apps:RefFlow'])]
    placeholder = not a.app
    levels = list(range(len(DARO_CPU_KHZ))) if a.levels == 'all' else [int(x) for x in a.levels.split(',')]
    dvfs = CpuDvfs(dry_run=a.dry_run)
    sampler = None
    if not a.dry_run:
        sampler = PowerSampler(Ina3221(a.rail), dvfs)
        sampler.start()
    fields = ['input', 'segment', 'repeat', 'level', 'freq_mhz', 'freq_khz_read', 'mode', 'app',
              'n_batches', 'events_per_batch_mean', 'events_per_batch_p95', 'speed_mps_mean',
              'busy_s', 'throughput_bps', 'served_bps', 'dropped', 'wall_s', 'cpu_util',
              'power_w', 'idle_power_w', 'dry_run', 'placeholder_apps']
    wf = open(a.out, 'w')
    w = csv.DictWriter(wf, fieldnames=fields)
    w.writeheader()
    try:
        for path in a.input:
            batches, width, height, bdt = load_batches(path, a.batch_dt)
            segs = [batches[i:i + a.segment_batches] for i in range(0, len(batches), a.segment_batches)]
            segs = [s for s in segs if len(s) >= max(10, a.segment_batches // 4)]
            print('%s: %d batches, %d segments' % (path, len(batches), len(segs)))
            for lvl in levels:
                khz = DARO_CPU_KHZ[lvl]
                dvfs.set_khz(khz)
                time.sleep(0.0 if a.dry_run else a.settle_s)
                idle = float('nan')
                if sampler is not None:
                    sampler.window_mean()
                    time.sleep(a.idle_s)
                    idle = sampler.window_mean()
                for si, seg in enumerate(segs):
                    n_ev = np.array([len(b[0]) for b in seg], float)
                    v = np.array([b[2] for b in seg], float)
                    for rep in range(a.repeat):
                        res, dropped, wall, util, power = run_segment(
                            apps, seg, width, height, bdt, a.mode, a.queue, sampler)
                        for name, spec in apps:
                            n, busy = res[spec]
                            w.writerow(dict(
                                input=os.path.basename(path), segment=si, repeat=rep, level=lvl,
                                freq_mhz=khz / 1000.0, freq_khz_read=dvfs.current_khz()[0],
                                mode=a.mode, app=name, n_batches=n,
                                events_per_batch_mean=float(n_ev.mean()),
                                events_per_batch_p95=float(np.percentile(n_ev, 95)),
                                speed_mps_mean=float(np.nanmean(v)) if np.isfinite(v).any() else '',
                                busy_s=busy, throughput_bps=n / busy if busy > 0 else float('nan'),
                                served_bps=n / wall if wall > 0 else float('nan'),
                                dropped=dropped[spec], wall_s=wall, cpu_util=util, power_w=power,
                                idle_power_w=idle, dry_run=int(a.dry_run), placeholder_apps=int(placeholder)))
                        wf.flush()
                    print('  level %d seg %d: N=%.0f done' % (lvl, si, n_ev.mean()))
    finally:
        wf.close()
        if sampler is not None:
            sampler.stop()
        dvfs.restore()
    print('wrote', a.out)


if __name__ == '__main__':
    main()
