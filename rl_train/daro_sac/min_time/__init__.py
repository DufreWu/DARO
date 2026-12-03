"""Minimum-mission-time SAC under QoS and battery constraints (constrained SAC, SAC-Lagrangian).

Research question: at different battery ageing levels, how to minimise the mission time
while keeping the application QoS and the battery constraints?

    min_pi  E[T_mission]
    s.t.    QoS_t >= QoS_min,  V_t >= V_min,  I_t <= I_max,  SOC_T >= SOC_min

Modules
-------
  env       MinTimeEnv: wraps envs.robot_env.RobotEnv (unchanged) with the state, action,
            time reward, per-step constraint costs and the training curriculum
  agent     ConstrainedSAC: SAC + one cost critic per constraint + Lagrange multipliers
  train     training loop (python -m min_time.train, from rl_train/daro_sac)
  evaluate  SOH sweep of a checkpoint and of the rule-based / Lagrangian controllers

Nothing outside this folder is modified; methods/ (Lag-RLS, DA-Lag-RLS) is only imported
for the comparison in evaluate.py.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / 'battery_model'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
