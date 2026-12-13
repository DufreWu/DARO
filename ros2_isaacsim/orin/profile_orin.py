#!/usr/bin/env python3
"""Offline event-replay profiling of APP-OP on the Jetson Orin NX (measured, no models).

PC side (h5py): convert an EVIS recording of the co-simulation into the binary batch file
read by app_op/app_op_replay, plus a per-batch index (events, speed, plateau):

    python3 orin/profile_orin.py export --h5 run/events.h5 --batches-csv run/batches.csv \
        --out rec/medium_s7.bin

Orin side (root for DVFS; python3 + numpy only):

    sudo -S python3 profile_orin.py run --bin rec/medium_s7.bin --segments 150:100,450:100 \
        --khz 499200,1984000 --mode capacity --repeat 3 --out raw/medium_s7_cap.csv

For every (segment, frequency, repeat) the harness replays the batches through the four
original APP-OP stages and this script records, over exactly the replay window:
  * INA3221 power of VDD_IN (module input), VDD_CPU_GPU_CV and VDD_SOC,
  * the CPU frequency actually reported by every cpufreq policy (min / max over the window),
  * system CPU utilisation (/proc/stat) and the harness's own CPU time (/proc/<pid>/stat),
  * cpu / tj temperature and the cpufreq cooling-device state (thermal throttling),
  * the harness's throughput, per-stage busy time and per-batch latency.
The original cpufreq settings (governor, min, max, setspeed of every policy) are saved
before the first change and written back on exit, also after an error or SIGINT/SIGTERM.
"""

from __future__ import print_function

import argparse
import csv
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, 'app_op', 'build', 'app_op_replay')
HWMON = '/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*'
CPUFREQ = '/sys/devices/system/cpu/cpufreq/policy*'


def _read(p):
    with open(p) as fh:
        return fh.read().strip()


def _write(p, v):
    with open(p, 'w') as fh:
        fh.write(str(v))


# --- export (PC) ------------------------------------------------------------------------
def export(a):
    import h5py
    with h5py.File(a.h5, 'r') as f:
        g = f['front_camera']
        t = np.asarray(g['t'], np.float64)
        x = np.asarray(g['x'], np.uint16)
        y = np.asarray(g['y'], np.uint16)
        p = np.asarray(g['p'], np.int8)
        w, h = int(g.attrs['width']), int(g.attrs['height'])
        attrs = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in g.attrs.items()}
    rows = list(csv.DictReader(open(a.batches_csv)))
    starts = np.array([float(r['t_start']) for r in rows])
    speed = np.array([float(r.get('speed_mps') or 'nan') for r in rows])
    n_ref = np.array([int(float(r['n_events'])) for r in rows]) if 'n_events' in rows[0] else None
    edges = np.concatenate([starts, [starts[-1] + a.batch_dt]])
    idx = np.searchsorted(t, edges - 1e-9)
    counts = np.diff(idx).astype(np.uint32)
    if n_ref is not None and not np.array_equal(counts, n_ref):
        bad = int(np.sum(counts != n_ref))
        print('warning: %d batches differ from batches.csv n_events' % bad)
    keep = np.arange(counts.size)
    if a.ranges:                       # only these batches (smaller files for the Orin)
        keep = np.concatenate([np.arange(int(f), int(f) + int(n)) for f, n in
                               (r.split(':') for r in a.ranges.split(','))])
        keep = keep[keep < counts.size]
    ev = np.concatenate([np.arange(idx[k], idx[k + 1]) for k in keep]) if keep.size else np.zeros(0, int)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'wb') as fh:
        fh.write(b'DAROEV2\0' if a.with_ts else b'DAROEV1\0')
        np.array([w, h, keep.size], np.uint32).tofile(fh)
        counts[keep].tofile(fh)
        starts[keep].astype(np.float64).tofile(fh)
        x[ev].tofile(fh)
        y[ev].tofile(fh)
        p[ev].tofile(fh)
        if a.with_ts:                  # DAROEV2: per-event timestamps (FA-Harris)
            t[ev].astype(np.float64).tofile(fh)
    with open(os.path.splitext(a.out)[0] + '.batches.csv', 'w') as fh:
        wr = csv.writer(fh)
        wr.writerow(['batch', 'orig_batch', 't_start', 'n_events', 'speed_mps'])
        for j, k in enumerate(keep):
            wr.writerow([j, int(k), '%.4f' % starts[k], int(counts[k]), '%.4f' % speed[k]])
    counts = counts[keep]
    meta = dict(source=os.path.abspath(a.h5), batches_csv=os.path.abspath(a.batches_csv),
                n_batches=int(counts.size), n_events=int(counts.sum()), width=w, height=h,
                ranges=a.ranges or 'all',
                batch_dt=a.batch_dt, evis_attrs=attrs)
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as fh:
        json.dump(meta, fh, indent=1, default=str)
    print('exported %d batches, %d events -> %s' % (counts.size, counts.sum(), a.out))


# --- platform (Orin) --------------------------------------------------------------------
class Dvfs(object):
    """Pins every cpufreq policy to one frequency; restores the saved settings exactly."""

    def __init__(self):
        self.pols = sorted(glob.glob(CPUFREQ))
        self.avail = {p: sorted(int(v) for v in _read(p + '/scaling_available_frequencies').split())
                      for p in self.pols}
        self.saved = {p: dict(gov=_read(p + '/scaling_governor'), lo=_read(p + '/scaling_min_freq'),
                              hi=_read(p + '/scaling_max_freq'),
                              sp=_read(p + '/scaling_setspeed') if os.path.exists(p + '/scaling_setspeed') else None)
                      for p in self.pols}
        self.restored = False

    def set_khz(self, khz):
        for p in self.pols:
            if khz not in self.avail[p]:
                raise ValueError('%d kHz not available on %s' % (khz, p))
            if int(_read(p + '/scaling_min_freq')) > khz:
                _write(p + '/scaling_min_freq', khz)
                _write(p + '/scaling_max_freq', khz)
            else:
                _write(p + '/scaling_max_freq', khz)
                _write(p + '/scaling_min_freq', khz)
            if _read(p + '/scaling_governor') == 'userspace':
                _write(p + '/scaling_setspeed', khz)

    def cur_khz(self):
        return [int(_read(p + '/scaling_cur_freq')) for p in self.pols]

    def restore(self):
        if self.restored:
            return
        for p, s in self.saved.items():
            _write(p + '/scaling_governor', s['gov'])
            _write(p + '/scaling_min_freq', self.avail[p][0])     # widen, then set exact values
            _write(p + '/scaling_max_freq', s['hi'])
            _write(p + '/scaling_min_freq', s['lo'])
            if s['gov'] == 'userspace' and s['sp'] not in (None, '<unsupported>'):
                _write(p + '/scaling_setspeed', s['sp'])
        self.restored = True


class Sampler(threading.Thread):
    """Samples rails, CPU frequency, temperatures and cooling states; per-window aggregates."""

    RAILS = ('VDD_IN', 'VDD_CPU_GPU_CV', 'VDD_SOC')

    def __init__(self, dvfs, rate_hz=100.0):
        threading.Thread.__init__(self)
        self.daemon = True
        self.dvfs, self.period = dvfs, 1.0 / rate_hz
        self.rail = {}
        for lab in glob.glob(HWMON + '/in*_label'):
            name = _read(lab)
            if name in self.RAILS:
                d, k = os.path.dirname(lab), os.path.basename(lab)[2:].split('_')[0]
                self.rail[name] = (d + '/in%s_input' % k, d + '/curr%s_input' % k)
        self.tz = {}
        for z in glob.glob('/sys/class/thermal/thermal_zone*'):
            typ = _read(z + '/type')
            if typ in ('cpu-thermal', 'tj-thermal'):
                self.tz[typ] = z + '/temp'
        self.cool = [c for c in glob.glob('/sys/class/thermal/cooling_device*')
                     if _read(c + '/type').startswith('cpufreq') or _read(c + '/type') == 'cpu-throttle-alert']
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self._reset()

    def _reset(self):
        self.buf = []

    def run(self):
        while not self.stop_evt.is_set():
            row = [time.time()]
            for r in self.RAILS:
                v, i = self.rail[r]
                row.append(float(_read(v)) * float(_read(i)) / 1e6)
            f = self.dvfs.cur_khz()
            row += [min(f), max(f)]
            row += [float(_read(self.tz[k])) / 1000.0 for k in ('cpu-thermal', 'tj-thermal')]
            row.append(max(int(_read(c + '/cur_state')) for c in self.cool) if self.cool else 0)
            with self.lock:
                self.buf.append(row)
            time.sleep(self.period)

    def window(self):
        with self.lock:
            b = np.array(self.buf, float) if self.buf else np.full((1, 9), np.nan)
            self._reset()
        n_unique = len(np.unique(b[:, 1])) if b.shape[0] > 1 else 0
        return dict(n_samples=b.shape[0], n_unique_vdd_in=n_unique,
                    p_in_w=b[:, 1].mean(), p_cpu_gpu_cv_w=b[:, 2].mean(), p_soc_w=b[:, 3].mean(),
                    p_in_std_w=b[:, 1].std(), f_min_khz=b[:, 4].min(), f_max_khz=b[:, 5].max(),
                    t_cpu_max_c=b[:, 6].max(), t_tj_max_c=b[:, 7].max(), cool_state_max=b[:, 8].max())


def cpu_stat():
    v = [float(x) for x in _read('/proc/stat').splitlines()[0].split()[1:]]
    return sum(v), v[3] + v[4]


def proc_cpu_s(pid):
    f = _read('/proc/%d/stat' % pid).rsplit(')', 1)[1].split()
    return (float(f[11]) + float(f[12])) / os.sysconf('SC_CLK_TCK')


def _i(x):
    """int for the progress line; -1 if no sample fell into a (very short) window"""
    return int(x) if x == x else -1


def run_one(a, first, count, sampler):
    cmd = [a.harness, '--input', a.bin, '--first', str(first), '--count', str(count),
           '--mode', a.mode, '--rate', str(a.rate), '--of', a.of, '--warmup', str(a.warmup)]
    batch_csv = None
    if a.batch_dir:
        batch_csv = os.path.join(a.batch_dir, 'b_%d.csv' % int(time.time() * 1e3))
        cmd += ['--csv', batch_csv]
    def _start(c):
        p = subprocess.Popen(c, stdin=subprocess.PIPE, stdout=subprocess.PIPE, universal_newlines=True)
        ln = p.stdout.readline()
        while ln and ln.strip() != 'READY':          # libraries may print to stdout
            ln = p.stdout.readline()
        if ln.strip() != 'READY':
            p.kill()
            raise RuntimeError('harness did not start (rc %s): %s' % (p.poll(), c[0]))
        return p

    def _result(p):
        ln = p.stdout.readline()
        while ln and not ln.startswith('{'):
            ln = p.stdout.readline()
        return json.loads(ln)

    # optional companion application run concurrently on the same batches (paced, real rate)
    co = None
    if a.co_harness:
        co = _start([a.co_harness, '--input', a.co_bin, '--first', str(first), '--count', str(count),
                     '--mode', 'paced', '--rate', str(a.rate), '--of', a.co_of, '--warmup', str(a.warmup)])
    pr = _start(cmd)
    c0, p0 = cpu_stat(), proc_cpu_s(pr.pid)
    sampler.window()
    t0 = time.time()
    for p in ([co] if co else []) + [pr]:
        p.stdin.write('GO\n')
        p.stdin.flush()
    summ = _result(pr)
    t1 = time.time()
    p1, c1 = proc_cpu_s(pr.pid), cpu_stat()
    co_summ = _result(co) if co else None
    win = sampler.window()
    for p in [pr] + ([co] if co else []):
        p.stdin.write('EXIT\n')
        p.stdin.flush()
        p.wait()
    ncpu = os.cpu_count()
    dt_tot, dt_idle = c1[0] - c0[0], c1[1] - c0[1]
    out = dict(summ)
    out.update(win)
    out.update(wall_py_s=t1 - t0, cpu_util_sys=1.0 - dt_idle / dt_tot if dt_tot > 0 else float('nan'),
               cpu_util_proc=(p1 - p0) / max(t1 - t0, 1e-9) / ncpu, proc_cpu_s=p1 - p0,
               batch_csv=os.path.basename(batch_csv) if batch_csv else '')
    if co_summ is not None:
        out.update({'co_' + k: v for k, v in co_summ.items()})
    return out


def run(a):
    if os.geteuid() != 0:
        sys.exit('needs root (cpufreq)')
    idx = list(csv.DictReader(open(os.path.splitext(a.bin)[0] + '.batches.csv')))
    nev = np.array([int(r['n_events']) for r in idx])
    spd = np.array([float(r['speed_mps']) for r in idx])
    segs = [tuple(int(v) for v in s.split(':')) for s in a.segments.split(',')]
    khz = [int(v) for v in a.khz.split(',')]
    if a.batch_dir:
        os.makedirs(a.batch_dir, exist_ok=True)
    dvfs = Dvfs()

    def _restore(*_):
        dvfs.restore()
        sys.exit(1)
    signal.signal(signal.SIGTERM, _restore)
    signal.signal(signal.SIGINT, _restore)
    sampler = Sampler(dvfs, a.sample_hz)
    sampler.start()
    new = not os.path.exists(a.out)
    fh = open(a.out, 'a')
    wr = None
    try:
        order = [(f, s, r) for r in range(a.repeat) for f in khz for s in segs] if a.interleave \
            else [(f, s, r) for f in khz for s in segs for r in range(a.repeat)]
        last_f, idle = None, {}
        for f, (first, count), rep in order:
            if f != last_f:
                dvfs.set_khz(f)
                time.sleep(a.settle_s)
                if a.idle_s > 0 and f not in idle:
                    sampler.window()
                    time.sleep(a.idle_s)
                    idle[f] = sampler.window()
                last_f = f
            res = run_one(a, first, count, sampler)
            sel = slice(first, first + count)
            row = dict(recording=os.path.basename(a.bin), first=first, count=count, repeat=rep,
                       set_khz=f, mode=a.mode, rate=a.rate if a.mode == 'paced' else '',
                       ev_mean=float(nev[sel].mean()), ev_p95=float(np.percentile(nev[sel], 95)),
                       ev_max=int(nev[sel].max()), speed_mean=float(np.nanmean(spd[sel])),
                       idle_p_in_w=idle.get(f, {}).get('p_in_w', float('nan')),
                       idle_t_cpu_c=idle.get(f, {}).get('t_cpu_max_c', float('nan')),
                       stamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
            row.update(res)
            if wr is None:
                wr = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new:
                    wr.writeheader()
            wr.writerow(row)
            fh.flush()
            print('%7d kHz seg %d+%d rep %d: N=%.0f thr=%.2f lat=%.3f P=%.2f W util=%.2f f=[%d,%d] T=%.1f cool=%d'
                  % (f, first, count, rep, row['ev_mean'], res['throughput_bps'], res['latency_mean_s'],
                     res['p_in_w'], res['cpu_util_sys'], _i(res['f_min_khz']), _i(res['f_max_khz']),
                     res['t_cpu_max_c'], _i(res['cool_state_max'])), flush=True)
            if a.cooldown_s > 0:
                time.sleep(a.cooldown_s)
    finally:
        fh.close()
        sampler.stop_evt.set()
        dvfs.restore()
        print('cpufreq restored:', {p: (_read(p + '/scaling_governor'), _read(p + '/scaling_min_freq'),
                                       _read(p + '/scaling_max_freq')) for p in dvfs.pols})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd')
    e = sub.add_parser('export')
    e.add_argument('--h5', required=True)
    e.add_argument('--batches-csv', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--batch-dt', type=float, default=0.04)
    e.add_argument('--ranges', default='', help='first:count[,...] batches to keep (default all)')
    e.add_argument('--with-ts', action='store_true', help='DAROEV2: append per-event timestamps')
    r = sub.add_parser('run')
    r.add_argument('--bin', required=True)
    r.add_argument('--segments', required=True, help='first:count[,first:count...] (batch indices)')
    r.add_argument('--khz', required=True, help='comma list of cpufreq frequencies (kHz)')
    r.add_argument('--mode', choices=('capacity', 'paced'), default='capacity')
    r.add_argument('--rate', type=float, default=25.0)
    r.add_argument('--of', choices=('cpu', 'gpu'), default='cpu')
    r.add_argument('--repeat', type=int, default=3)
    r.add_argument('--interleave', action='store_true', help='repeat loop outermost')
    r.add_argument('--warmup', type=int, default=5)
    r.add_argument('--settle-s', type=float, default=1.0)
    r.add_argument('--idle-s', type=float, default=0.0, help='idle power window per frequency')
    r.add_argument('--cooldown-s', type=float, default=0.0)
    r.add_argument('--sample-hz', type=float, default=100.0)
    r.add_argument('--batch-dir', default='', help='keep the per-batch timing CSVs here')
    r.add_argument('--harness', default=HARNESS)
    r.add_argument('--co-harness', default='', help='companion application run concurrently (paced)')
    r.add_argument('--co-bin', default='', help='batch file of the companion application')
    r.add_argument('--co-of', default='cpu')
    r.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'export':
        export(a)
    elif a.cmd == 'run':
        run(a)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
