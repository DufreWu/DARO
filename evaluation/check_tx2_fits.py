"""Reproduce the fit statistics of the TX2 computing and throughput models (Section V-A).

    python -m evaluation.check_tx2_fits

Prints the utilization power fit (P0, K_U, event capacity C, RMSE) refitted to the digitized
board-power table, and the RMSE of the throughput model against the digitized throughput data
(envs/data/throughput_high_complexity.csv). The motor fit and the events-per-batch table are
stated directly in envs/robot_env.py.
"""
from pathlib import Path

import numpy as np

from envs.robot_env import (COMP_K_U_W_PER_GHZ, COMP_P0_W, RobotParams, compute_throughput,
                            fit_compute_power)

DATA = Path(__file__).resolve().parents[1] / 'envs' / 'data' / 'throughput_high_complexity.csv'


def throughput_fit_error(path: Path = DATA, complexity: float = 3.0):
    """(n, rmse, max_err) of compute_throughput against the digitized data (columns v1..v5 m/s)."""
    rows = [ln.strip().split(',') for ln in path.read_text().splitlines()
            if ln.strip() and not ln.startswith('#')]
    speeds = [float(h[1:]) for h in rows[0][1:]]
    err = [compute_throughput(v, float(r[0]) / 1000.0, complexity) - float(x)
           for r in rows[1:] for v, x in zip(speeds, r[1:]) if x]
    err = np.asarray(err)
    return len(err), float(np.sqrt(np.mean(err ** 2))), float(np.max(np.abs(err)))


def main():
    p = RobotParams()
    print(f'motor: P(v) = {p.motor_base_w} + {p.motor_linear_w_per_mps} v '
          f'+ {p.motor_cubic_w_per_mps3} v^3 W')
    p0, k_u, cap, rmse, mx = fit_compute_power()
    print(f'compute power refit: P0 = {p0:.3f} W, K_U = {k_u:.3f} W/GHz, C = {cap:.4g} events/s/GHz, '
          f'RMSE = {rmse:.2f} W, max = {mx:.2f} W (constants in code: P0 = {COMP_P0_W}, '
          f'K_U = {COMP_K_U_W_PER_GHZ})')
    n, rmse, mx = throughput_fit_error()
    print(f'throughput: n = {n}, RMSE = {rmse:.2f} batch/s, max = {mx:.2f} batch/s')


if __name__ == '__main__':
    main()
