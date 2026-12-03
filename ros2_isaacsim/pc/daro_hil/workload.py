"""Measured perception workload: events per batch of the event camera vs complexity and speed.

    speed [m/s]     0.5    1.0    1.5    2.0    2.5    3.0    3.5    4.0    4.5    5.0
    low (c=1)      12.0   12.3   12.8   12.9   13.5   14.0   14.7   16.0   17.5   18.5  k
    moderate (c=2) 15.7   16.6   17.4   18.4   20.0   21.3   23.4   27.3   34.0   40.7  k
    high (c=3)     27.7   30.0   32.5   33.9   36.8   38.8   41.6   44.0   47.9   50.1  k

Same table as envs/robot_env.py (EVENT_V, EVENT_N). Piecewise linear in the speed (linear
extrapolation outside 0.5..5 m/s) and in the complexity (clipped to [1, 3]).
"""

from __future__ import annotations

import numpy as np

SPEEDS = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
EVENTS_PER_BATCH = {
    1.0: 1e3 * np.array([12.00, 12.27, 12.80, 12.87, 13.47, 14.00, 14.67, 16.00, 17.47, 18.53]),
    2.0: 1e3 * np.array([15.73, 16.60, 17.40, 18.40, 20.00, 21.27, 23.40, 27.27, 34.00, 40.73]),
    3.0: 1e3 * np.array([27.73, 30.00, 32.53, 33.87, 36.80, 38.80, 41.60, 44.00, 47.87, 50.13]),
}
ZONE_C = {'low': 1.0, 'medium': 2.0, 'high': 3.0}


def _interp_extrap(x: float, xp: np.ndarray, fp: np.ndarray) -> float:
    i = int(np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2))
    return float(fp[i] + (fp[i + 1] - fp[i]) * (x - xp[i]) / (xp[i + 1] - xp[i]))


def target_events_per_batch(speed: float, complexity: float) -> float:
    """Measured workload at any speed >= 0 and complexity in [1, 3] (clipped)."""
    levels = np.array(sorted(EVENTS_PER_BATCH))
    c = float(np.clip(complexity, levels[0], levels[-1]))
    v = max(0.0, float(speed))
    n = np.array([_interp_extrap(v, SPEEDS, EVENTS_PER_BATCH[k]) for k in levels])
    return float(max(0.0, np.interp(c, levels, n)))


def resample_events(ev: np.ndarray, n_target: int, width: int, height: int,
                    batch_dt: float, rng: np.random.Generator) -> np.ndarray:
    """Return a batch with exactly n_target events, keeping the scene's event structure.

    More events than the target: uniform subsampling. Fewer: the scene events are
    replicated with a +-1 px / within-batch time jitter (the spatial and polarity
    distribution of the scene is kept). No scene events: uniform random events.
    """
    n = len(ev)
    n_target = int(max(0, n_target))
    if n_target == n:
        return ev
    if n > n_target:
        keep = np.sort(rng.choice(n, size=n_target, replace=False))
        return ev[keep]
    out = np.empty(n_target, dtype=ev.dtype)
    out[:n] = ev
    extra = n_target - n
    if n == 0:
        out['x'] = rng.integers(0, width, extra)
        out['y'] = rng.integers(0, height, extra)
        out['t'] = rng.random(extra) * batch_dt
        out['p'] = rng.choice(np.array([-1, 1], dtype=np.int8), extra)
    else:
        src = ev[rng.integers(0, n, extra)]
        out['x'][n:] = np.clip(src['x'].astype(np.int64) + rng.integers(-1, 2, extra), 0, width - 1)
        out['y'][n:] = np.clip(src['y'].astype(np.int64) + rng.integers(-1, 2, extra), 0, height - 1)
        out['t'][n:] = np.clip(src['t'] + rng.normal(0.0, 0.1 * batch_dt, extra), 0.0, batch_dt * 0.999)
        out['p'][n:] = src['p']
    return out[np.argsort(out['t'], kind='stable')]
