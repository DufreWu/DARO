"""Run logging of the co-simulation: meta.json, control.csv, batches.csv, frames.csv."""

from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .plant import DARO_ROOT


def obs_names(n_apps: int = 2) -> list:
    return (['obs_speed', 'obs_cpu_ghz', 'obs_soc_bms', 'obs_soh', 'obs_temp_c', 'obs_voltage_v',
             'obs_d_remaining_m', 'obs_current_a'] + [f'obs_thr_{i}' for i in range(n_apps)]
            + [f'obs_qref_{i}' for i in range(n_apps)] + ['obs_L_m', 'obs_frac_remaining'])


def _git(*args, cwd=DARO_ROOT) -> str:
    try:
        return subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ''


def version_info(evis_path: str | None = None) -> dict:
    info = dict(python=platform.python_version(), numpy=np.__version__,
                git_commit=_git('rev-parse', 'HEAD'), git_branch=_git('rev-parse', '--abbrev-ref', 'HEAD'),
                git_dirty=_git('status', '--porcelain', '--untracked-files=no'),
                host=platform.node())
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
    except Exception:  # noqa: BLE001
        pass
    try:
        from isaacsim.core.version import get_version   # noqa: WPS433
        info['isaac_sim'] = '.'.join(str(x) for x in get_version()[:3])
    except Exception:  # noqa: BLE001
        try:
            import importlib.metadata as md
            info['isaac_sim'] = md.version('isaacsim')
        except Exception:  # noqa: BLE001
            pass
    if evis_path:
        p = Path(evis_path).expanduser()
        info.update(evis_commit=_git('rev-parse', 'HEAD', cwd=p), evis_path=str(p))
    return info


def _flat(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, (list, tuple, np.ndarray)):
            for i, x in enumerate(v):
                out[f'{k}_{i}'] = x
        elif isinstance(v, dict):
            out[k] = json.dumps(v)
        else:
            out[k] = v
    return out


class _Csv:
    def __init__(self, path: Path):
        self.path, self.fh, self.w, self.keys = path, None, None, None

    def write(self, row: dict):
        row = _flat(row)
        if self.w is None:
            self.keys = list(row)
            self.fh = open(self.path, 'w', newline='')
            self.w = csv.DictWriter(self.fh, fieldnames=self.keys, extrasaction='ignore')
            self.w.writeheader()
        missing = [k for k in row if k not in self.keys]
        if missing:   # new columns (e.g. termination fields): keep them in a side file
            with open(self.path.with_suffix('.extra.jsonl'), 'a') as fh:
                fh.write(json.dumps({k: row[k] for k in missing}, default=str) + '\n')
        self.w.writerow(row)

    def close(self):
        if self.fh:
            self.fh.close()


class RunLogger:
    def __init__(self, out_dir, frames: bool = True):
        self.dir = Path(out_dir).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.control = _Csv(self.dir / 'control.csv')
        self.batches = _Csv(self.dir / 'batches.csv')
        self.frames = _Csv(self.dir / 'frames.csv') if frames else None
        self.episodes = []
        self.wall0 = time.time()

    def control_row(self, episode: int, seed: int, obs, action: dict, info: dict, wall_s: float):
        row = dict(episode=episode, seed=seed, wall_s=wall_s, action_speed=action['speed'],
                   action_cpu_ghz=action['cpu_frequency'])
        row.update({k: float(v) for k, v in zip(obs_names(len(info.get('throughput', [0, 0]))), obs)})
        row.update({k: v for k, v in info.items() if k not in ('cell',)})
        self.control.write(row)

    def batch_rows(self, episode: int, rows: list):
        for r in rows:
            self.batches.write(dict(episode=episode, **r))

    def frame_row(self, row: dict):
        if self.frames is not None:
            self.frames.write(row)

    def write_meta(self, meta: dict):
        with open(self.dir / 'meta.json', 'w') as fh:
            json.dump(meta, fh, indent=2, default=lambda o: o if not isinstance(o, float) or math.isfinite(o) else str(o))

    def close(self):
        for c in (self.control, self.batches, self.frames):
            if c is not None:
                c.close()
