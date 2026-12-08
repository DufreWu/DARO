"""Compose a supplementary-video segment from Isaac Sim software-in-the-loop recordings.

Each row is one mission (method): onboard RGB camera, emulated event camera, live status;
the bottom panel draws the speed, CPU frequency and running mean QoS-violation tracks of all rows on a shared
mission-time axis. Rows are aligned at their mission start; a finished mission freezes
and shows its completion time.

Inputs per row: the trajectory CSV written by ros2_isaacsim/pc/mission_node.py (needs the
t_sim_abs column), and the raw folder of the Isaac session (isaac_chase.mp4,
isaac_meta.json, events/index.csv). All three share the odometry clock.

    python videos/compose_video.py --title ... --subtitle ... --speedup 12 \
        --row "DARO|logs/video_sil/x/traj/DA-...csv|videos/raw/x" \
        --row "BA-EPD+SOH|logs/video_sil/x/traj/BA-EPD+SOH_seed42.csv|videos/raw/x" \
        --out videos/x.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
COLORS = [(31, 119, 180), (230, 120, 20), (44, 160, 44), (148, 103, 189)]  # RGB
INK, MUTED, GRID, BG = (25, 25, 30), (110, 110, 120), (225, 225, 230), (255, 255, 255)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
RESERVE = 0.05


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


class Row:
    def __init__(self, label, traj, raw, color):
        self.label, self.color = label, color
        rows = list(csv.DictReader(open(traj)))
        f = lambda k: np.array([float(r[k]) for r in rows])
        self.t = f('t_s')                       # mission time at the end of each step
        self.t_abs = f('t_sim_abs')
        self.t0 = float(self.t_abs[0] - self.t[0])
        self.v, self.cpu, self.soc = f('speed_mps'), f('cpu_ghz'), f('soc')
        self.dist, self.qos = f('distance_m'), f('qos_violation')
        self.zone = [r.get('zone', '') for r in rows]
        self.T = float(self.t[-1])
        self.completed = rows[-1].get('completed') in ('True', '1', '1.0')
        raw = Path(raw)
        meta = json.loads((raw / 'isaac_meta.json').read_text())
        self.v_start, self.v_fps = float(meta['start_time']), float(meta['fps'])
        self.cap = cv2.VideoCapture(str(raw / 'isaac_chase.mp4'))
        self.cap_i, self.cap_img = -1, None
        idx = np.loadtxt(raw / 'events' / 'index.csv', delimiter=',', dtype=str)
        self.ev_t = idx[:, 0].astype(float)
        self.ev_n = idx[:, 1].astype(int)
        self.ev_f = [raw / 'events' / n for n in idx[:, 2]]

    def step_at(self, tau):
        return int(np.clip(np.searchsorted(self.t, tau), 0, len(self.t) - 1))

    def rgb_at(self, tau):
        k = int(round((self.t0 + min(tau, self.T) - self.v_start) * self.v_fps))
        if k < self.cap_i:          # never needed when tau increases
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            self.cap_i = k - 1
        while self.cap_i < k:
            ok = self.cap.grab()
            if not ok:
                break
            self.cap_i += 1
        if self.cap_i == k or self.cap_img is None:
            ok, img = self.cap.retrieve()
            if ok:
                self.cap_img = img[:, :, ::-1]
        return self.cap_img

    def events_at(self, tau):
        t = self.t0 + min(tau, self.T)
        j = int(np.clip(np.searchsorted(self.ev_t, t), 0, len(self.ev_t) - 1))
        img = cv2.imread(str(self.ev_f[j]))
        return img[:, :, ::-1], int(self.ev_n[j])


def paste(canvas, img, x, y, w, h):
    canvas[y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


class Plot:
    def __init__(self, x, y, w, h, title, unit, ymin, ymax, tmax, hline=None, fmt=None):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.fmt = fmt
        self.title, self.unit, self.ymin, self.ymax, self.tmax = title, unit, ymin, ymax, tmax
        self.hline = hline
        self.px0, self.py0, self.pw, self.ph = x + 62, y + 38, w - 80, h - 80

    def X(self, t):
        return self.px0 + self.pw * np.asarray(t) / self.tmax

    def Y(self, v):
        return self.py0 + self.ph * (1 - (np.asarray(v) - self.ymin) / (self.ymax - self.ymin))

    def background(self, d: ImageDraw.ImageDraw):
        d.text((self.x + 4, self.y + 4), f'{self.title} [{self.unit}]', font=font(22, True), fill=INK)
        for v in np.linspace(self.ymin, self.ymax, 5):
            yy = float(self.Y(v))
            d.line([(self.px0, yy), (self.px0 + self.pw, yy)], fill=GRID, width=1)
            lab = self.fmt.format(v) if self.fmt else (f'{v:.2f}' if self.ymax - self.ymin < 3 else f'{v:.1f}')
            d.text((self.px0 - 8, yy), lab, font=font(16),
                   fill=MUTED, anchor='rm')
        step = nice_step(self.tmax / 60.0)
        for m in np.arange(0, self.tmax / 60.0 + 1e-9, step):
            xx = float(self.X(m * 60))
            d.line([(xx, self.py0 + self.ph), (xx, self.py0 + self.ph + 5)], fill=MUTED, width=1)
            d.text((xx, self.py0 + self.ph + 8), f'{m:g}', font=font(16), fill=MUTED, anchor='mt')
        d.text((self.px0 + self.pw, self.py0 + self.ph + 28), 'mission time [min]', font=font(16),
               fill=MUTED, anchor='rt')
        d.line([(self.px0, self.py0 + self.ph), (self.px0 + self.pw, self.py0 + self.ph)], fill=MUTED, width=1)
        if self.hline is not None:
            yy = float(self.Y(self.hline[0]))
            for xs in range(int(self.px0), int(self.px0 + self.pw), 14):
                d.line([(xs, yy), (min(xs + 7, self.px0 + self.pw), yy)], fill=(200, 40, 40), width=2)
            d.text((self.px0 + 6, yy - 4), self.hline[1], font=font(15), fill=(200, 40, 40),
                   anchor='lb')

    def draw(self, canvas, t, v, color):
        if len(t) < 2:
            return
        pts = np.stack([self.X(t), self.Y(np.clip(v, self.ymin, self.ymax))], 1).astype(np.int32)
        cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pts[-1]), 6, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pts[-1]), 6, BG, 2, cv2.LINE_AA)


def nice_step(span):
    for s in (0.5, 1, 2, 5, 10):
        if span / s <= 8:
            return s
    return 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--title', required=True)
    ap.add_argument('--subtitle', default='')
    ap.add_argument('--row', action='append', required=True, help='label|traj.csv|raw_dir')
    ap.add_argument('--speedup', type=float, default=10.0)
    ap.add_argument('--hold', type=float, default=3.0, help='seconds to hold the final frame')
    ap.add_argument('--soc-range', default='auto', help='unused (kept for old command lines); SOC is in the status panel')
    ap.add_argument('--out', required=True)
    ap.add_argument('--preview', type=float, default=None, help='write one PNG at this mission time [s]')
    a = ap.parse_args()

    rows = [Row(*spec.split('|'), COLORS[i]) for i, spec in enumerate(a.row)]
    tmax = max(r.T for r in rows)
    # running mean of the QoS violations: share of the control steps so far below the
    # required throughput [%] (the same quantity as in the status panel and the summary).
    # The axis is scaled to the values after the first WARM steps; the first few steps,
    # where one violation is a large share, are clipped at the top of the plot.
    WARM = 60
    for r in rows:
        r.qos_mean = 100.0 * np.cumsum(r.qos > 0) / np.arange(1, len(r.qos) + 1)
    peak = max(float(r.qos_mean[WARM:].max()) if len(r.qos_mean) > WARM else float(r.qos_mean.max())
               for r in rows)
    q_hi = next(c for c in (2, 4, 8, 12, 20, 24, 40, 60, 100) if c >= 1.2 * peak)

    # ---------- static layout ----------
    n = len(rows)
    top, row_h = 104, 300 if n == 2 else 420
    rgb_w = int(row_h * 16 / 9) if n == 2 else 640
    rgb_h = row_h - 30 if n == 2 else 360
    rgb_w = int(rgb_h * 16 / 9)
    ev_w = int(rgb_h * 346 / 260)
    label_w = 210
    x_rgb, x_ev = label_w + 20, label_w + 20 + rgb_w + 16
    x_st = x_ev + ev_w + 24
    plot_y = top + n * row_h + 10
    plot_h = H - plot_y - 10
    pw = (W - 40) // 3
    plots = [Plot(20, plot_y, pw, plot_h, 'Speed', 'm/s', 0.0, 5.0, tmax),
             Plot(20 + pw, plot_y, pw, plot_h, 'CPU frequency', 'GHz', 0.3, 2.1, tmax),
             Plot(20 + 2 * pw, plot_y, pw, plot_h, 'QoS violations, mean', '% of steps', 0.0, q_hi, tmax,
                  fmt='{:.1f}' if q_hi < 10 else '{:.0f}')]

    bg = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(bg)
    d.text((24, 16), a.title, font=font(34, True), fill=INK)
    d.text((24, 62), a.subtitle, font=font(20), fill=MUTED)
    d.text((W - 24, 20), f'Isaac Sim software-in-the-loop  |  playback x{a.speedup:g}', font=font(18),
           fill=MUTED, anchor='ra')
    d.text((W - 24, 46), 'battery, power and throughput: models of the paper', font=font(16),
           fill=MUTED, anchor='ra')
    for i, r in enumerate(rows):
        y = top + i * row_h
        d.rectangle([20, y + 8, 28, y + rgb_h + 8], fill=r.color)
        size = 26
        while d.textlength(r.label, font=font(size, True)) > label_w - 30 and size > 14:
            size -= 1
        d.text((40, y + 12), r.label, font=font(size, True), fill=INK)
        d.text((x_rgb, y + rgb_h + 10), 'onboard camera (RGB)', font=font(15), fill=MUTED)
        d.text((x_ev, y + rgb_h + 10), 'event camera (emulated, 40 ms batch)', font=font(15), fill=MUTED)
    for p in plots:
        p.background(d)
    # legend in the speed plot
    lx = plots[0].px0 + 10
    for i, r in enumerate(rows):
        d.line([(lx, plots[0].y + 30 + 10), (lx + 26, plots[0].y + 30 + 10)], fill=r.color, width=4)
        tw = d.textlength(r.label, font=font(16))
        d.text((lx + 32, plots[0].y + 30 + 10), r.label, font=font(16), fill=INK, anchor='lm')
        lx += 32 + tw + 24
    bg = np.array(bg)

    def frame(tau):
        c = bg.copy()
        for i, r in enumerate(rows):
            y = top + i * row_h + 8
            paste(c, r.rgb_at(tau), x_rgb, y, rgb_w, rgb_h)
            ev, nev = r.events_at(tau)
            paste(c, ev, x_ev, y, ev_w, rgb_h)
            k = r.step_at(tau)
            m = r.t <= tau
            for p, v in zip(plots, (r.v, r.cpu, r.qos_mean)):
                p.draw(c, np.r_[0.0, r.t[m]], np.r_[v[0], v[m]], r.color)
            r._k, r._nev = k, nev
        img = Image.fromarray(c)
        d = ImageDraw.Draw(img)
        for i, r in enumerate(rows):
            y = top + i * row_h + 8
            k, done = r._k, tau >= r.T
            tt = min(tau, r.T)
            lines = [('mission time', f'{int(tt // 60):d}:{int(tt % 60):02d} min'),
                     ('distance', f'{r.dist[k] / 1000:.2f} km'),
                     ('speed', f'{r.v[k]:.2f} m/s'),
                     ('CPU frequency', f'{r.cpu[k]:.2f} GHz'),
                     ('battery SOC', f'{100 * r.soc[k]:.1f} %'),
                     ('QoS violations', f'{100 * np.mean(r.qos[:k + 1] > 0):.1f} % of steps'),
                     ('scene complexity', r.zone[k] or '-')]
            for j, (kname, val) in enumerate(lines):
                d.text((x_st, y + 6 + j * 34), kname, font=font(19), fill=MUTED)
                d.text((x_st + 210, y + 6 + j * 34), val, font=font(21, True), fill=INK)
            if done:
                msg = (f'completed in {r.T / 60:.1f} min' if r.completed else 'mission not completed')
                if r.soc[-1] < RESERVE - 1e-9:
                    msg += ', below SOC reserve'
                d.rounded_rectangle([x_rgb + 12, y + 12, x_rgb + 12 + d.textlength(msg, font=font(24, True)) + 24,
                                     y + 52], 8, fill=(255, 255, 255))
                d.text((x_rgb + 24, y + 32), msg, font=font(24, True), fill=r.color, anchor='lm')
        return np.array(img)

    if a.preview is not None:
        Image.fromarray(frame(a.preview)).save(a.out)
        return
    taus = np.arange(0.0, tmax + 1e-9, a.speedup / FPS)
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{W}x{H}', '-r', str(FPS), '-i', 'pipe:0', '-c:v', 'libx264',
                           '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium',
                           '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
    last = None
    for tau in taus:
        last = frame(tau)
        ff.stdin.write(last.tobytes())
    last = frame(tmax + 1.0)
    for _ in range(int(a.hold * FPS)):
        ff.stdin.write(last.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f'{a.out}: {len(taus) / FPS + a.hold:.1f} s')


if __name__ == '__main__':
    main()
