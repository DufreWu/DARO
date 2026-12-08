"""Assemble the supplementary video: intro card, per-scenario cards and segments, summary card.

The summary numbers are read from the runs.jsonl files of the Isaac Sim software-in-the-loop
missions (logs/video_sil), not typed in.

    python videos/make_supplementary.py   -> videos/DARO_supplementary.mp4
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
V, L = ROOT / 'videos', ROOT / 'logs' / 'video_sil'
SEG = V / 'segments'
W, H, FPS = 1920, 1080, 30
INK, MUTED, ACCENT = (25, 25, 30), (110, 110, 120), (31, 119, 180)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
DARO = 'DA-Lag-RLS (w=16000)'


def f(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def runs(sub):
    out = {}
    for line in (L / sub / 'runs.jsonl').read_text().splitlines():
        r = json.loads(line)
        out[r['policy']] = r
    return out


def card(path, title, lines, foot=None):
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 18, H], fill=ACCENT)
    d.text((140, 260), title, font=f(54, True), fill=INK)
    y = 380
    for ln in lines:
        bold = ln.startswith('*')
        d.text((140, y), ln.lstrip('*'), font=f(32, bold), fill=INK if bold else (60, 60, 70))
        y += 58
    if foot:
        import textwrap
        for i, ln in enumerate(textwrap.wrap(foot, 120)):
            d.text((140, H - 170 + 36 * i), ln, font=f(24), fill=MUTED)
    img.save(path)


def table_card(path, title, header, rows, notes):
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 18, H], fill=ACCENT)
    d.text((120, 110), title, font=f(48, True), fill=INK)
    xs = [120, 760, 1020, 1240, 1480, 1700]
    y = 230
    for x, h in zip(xs, header):
        d.text((x, y), h, font=f(26, True), fill=MUTED)
    y += 50
    d.line([(120, y), (1820, y)], fill=(200, 200, 205), width=2)
    for row in rows:
        y += 18
        if row is None:
            d.line([(120, y), (1820, y)], fill=(230, 230, 235), width=1)
            continue
        for i, (x, c) in enumerate(zip(xs, row)):
            d.text((x, y), c, font=f(28, i == 1 and c.startswith('DARO')), fill=INK)
        y += 46
    y += 30
    for n in notes:
        d.text((120, y), n, font=f(24), fill=MUTED)
        y += 38
    img.save(path)


def still(png, seconds, out):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-loop', '1', '-i', str(png), '-t', str(seconds),
                    '-r', str(FPS), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(out)],
                   check=True)


def main():
    tmp = V / 'cards'
    tmp.mkdir(exist_ok=True)
    note = ('Visualization in Isaac Sim (software-in-the-loop): Isaac Sim provides the rover motion and '
            'the camera; battery, power and throughput use the models of the paper. Not a hardware test.')
    card(tmp / '0_intro.png', 'DARO: Battery Degradation-Aware Runtime Optimization',
         ['of Mechanical and Computing Resources for Mobile Robots', '',
          '*Supplementary video',
          'DARO jointly selects the robot speed and the CPU frequency at runtime',
          'to shorten missions while keeping perception QoS and the battery reserve.',
          'Each scenario compares DARO with a rule-based baseline on the same route.'],
         foot=note)
    card(tmp / '1_switch.png', 'Scenario 1: workload switching',
         ['The scene complexity (object density) changes along the route.',
          'The event-camera workload and the required CPU frequency change with it.',
          '3 km mission, full charge, fresh battery.', '',
          '*DARO vs. BA-EPD+SOH (fixed driving modes with SOH estimation)'], foot=note)
    card(tmp / '2a_fresh.png', 'Scenario 2: battery degradation',
         ['Same 5 km mission and the same initial charge (SOC 19.4 %),',
          'first with a fresh battery (SOH 100 %), then with an aged battery (SOH 80 %).',
          'With the aged battery, less energy is available above the 5 % SOC reserve.', '',
          '*DARO vs. QoS-EPD (QoS-constrained energy-minimizing baseline)'], foot=note)
    card(tmp / '3_tight.png', 'Scenario 3: tight energy budget with an aged battery',
         ['Aged battery (SOH 80 %); the initial charge only just suffices for',
          'energy-optimal driving over the 5 km mission (low scene complexity).', '',
          '*DARO vs. BA-EPD+SOH'], foot=note)

    # summary from the logs
    rows = []
    spec = [('Workload switching', 'switch', 'BA-EPD+SOH'),
            ('Degradation, SOH 100 %', 'fresh_aged/soh100', 'QoS-EPD'),
            ('Degradation, SOH 80 %', 'fresh_aged/soh080', 'QoS-EPD'),
            ('Tight budget, SOH 80 %', 'tight', 'BA-EPD+SOH')]
    for name, sub, base in spec:
        if not (L / sub / 'runs.jsonl').exists():
            continue
        r = runs(sub)
        for i, (lab, key) in enumerate((('DARO', DARO), (base, base))):
            m = r[key]
            rows.append([name if i == 0 else '', lab, f"{m['mission_time_s'] / 60:.1f}",
                         f"{m['energy_kj']:.1f}", f"{m['qos_viol_pct']:.1f}",
                         f"{100 * m['final_soc']:.1f}" + (' *' if m['reserve_viol'] else '')])
        rows.append(None)
    table_card(tmp / '9_summary.png', 'Summary of the missions shown (one run each)',
               ['scenario', 'method', 'time [min]', 'energy [kJ]', 'QoS viol. [%]', 'final SOC [%]'],
               rows[:-1],
               [('* below the 5 % SOC reserve.  ' if any(r and r[-1].endswith('*') for r in rows) else '')
                + 'QoS violation: share of control steps below the required throughput. SOC reserve: 5 %.',
                'Single missions in Isaac Sim (software-in-the-loop); the statistical evaluation over 159 scenarios',
                'is reported in the paper.'])

    parts = []
    order = [('0_intro', None, 7), ('1_switch', '1_switch', 5), ('2a_fresh', '2a_fresh', 6),
             (None, '2b_aged', 0), ('3_tight', '3_tight', 5), ('9_summary', None, 10)]
    for c, s, sec in order:
        if c is not None:
            out = tmp / f'{c}.mp4'
            still(tmp / f'{c}.png', sec, out)
            parts.append(out)
        if s is not None and (SEG / f'{s}.mp4').exists():
            parts.append(SEG / f'{s}.mp4')
    lst = tmp / 'list.txt'
    lst.write_text(''.join(f"file '{p}'\n" for p in parts))
    out = V / 'DARO_supplementary.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-preset', 'slow',
                    '-movflags', '+faststart', str(out)], check=True)
    print(out)


if __name__ == '__main__':
    main()
