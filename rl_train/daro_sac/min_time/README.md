# Minimum mission time under QoS and battery constraints (constrained SAC)

Research question: **at different battery ageing levels, how should the rover choose its
speed and CPU frequency to minimise the mission time while keeping the application QoS
and the battery constraints?** Earlier results showed that the SOH hardly moves the
energy-optimal configuration but clearly changes the achievable mission time; this
folder studies that trade-off with RL.

All code lives in `rl_train/daro_sac/min_time/`. `envs/`, `methods/` (Lag-RLS,
DA-Lag-RLS) and `evaluation/` are not modified; they are only imported.

## Problem

$$\min_\pi \ \mathbb{E}_\pi[T_\text{mission}] \quad \text{s.t.}\quad
QoS_t \ge QoS_\min,\ V_t \ge V_\min,\ I_t \le I_\max,\ SOC_T \ge SOC_\min$$

| | Definition (`env.py`) |
|---|---|
| State | `[SOC, SOH, V, I, v_t, d_remaining]` (`--obs paper`); default `--obs ext` adds `[f_CPU, min_i thr_i/QoS_i, L]` because the workload complexity is hidden and the QoS constraint is otherwise not observable |
| Action | `[v_cmd, f_CPU]`, tanh-squashed in [-1, 1]² → v ∈ [0.5, 5] m/s, f on the 11 TX2 DVFS levels (0.50–2.04 GHz). **No f_GPU**: the plant (and the HIL perception apps) run on the TX2 CPU only, so there is no GPU power or throughput model to act on |
| Reward | `r_t = −(Δt − Δd/v_max)·0.1`, i.e. −Δt plus the potential −d_remaining/v_max: Σr = −(T − L/v_max)·0.1, so maximal return ⇔ minimal T, with a dense signal. An unfinished mission gets −d_remaining/(1 m/s)·0.1 |
| Costs | per step, true plant: `qos` = 1[min thr < QoS], `volt` = 1[V < V_min], `curr` = 1[I > I_max], `soc` = 1[SOC < SOC_min] (+1 if unfinished) |
| Limits | QoS-violating steps ≤ 1 %, V/I-violating steps ≤ 0.2 %, missions ending below SOC_min or unfinished ≤ 2 % |

Constraint values (`MinTimeConfig`, change with `--v-min/--i-max/--soc-min`):

* **SOC_min = 0.05**, the paper's reserve.
* **V_min = 12.7 V** (3.175 V/cell). The pack sags only 0.1–0.5 V under load, so V_min only
  binds near the end of a tight mission, and earlier for an aged cell (OCV and R0 depend on
  SOH): at SOC = 0.05 and 25 W, V = 12.87 / 12.66 / 12.53 V at SOH 1.0 / 0.9 / 0.8.
  The BMS cut-off of 12.0 V would never bind before SOC_min.
* **I_max = 2.0 A** (~27 W). The 60 C pack never limits the 1–3 A the rover draws, so
  I_max is a design limit (e.g. a fuse or a converter rating), chosen so that it binds at
  5 m/s with a high CPU frequency; the aged cell needs more current for the same power.

These two values are illustrative and should be set to the real limits of the platform.

## Algorithm (`agent.py`)

SAC-Lagrangian: twin reward critic, twin cost critic with one output per constraint
(pessimistic max over the twins), auto-tuned temperature, actor loss
`(α log π − Q_r + Σ_k λ_k Q_c,k) / (1 + Σ_k λ_k)`, and projected dual ascent on the
episode statistics of the last 20 episodes:
`λ_k ← max(0, λ_k + 0.05·(J_k − limit_k)/max(limit_k, 0.01))`.
This Lagrangian is the RL one in this folder; it is unrelated to the Lag-RLS controller.

Training curriculum (`MinTimeEnv.sample_options`): SOH ~ U[0.8, 1], complexity
{1, 2, 3}, mission 1/2/5 km, SOC0 tight (`tight_soc_init`, k ~ U[0.95, 1.5]) in 50 %
of the episodes else U[0.3, 1], complexity switching in 30 %, ±10 % complexity jitter,
observation noise.

## Usage (from `rl_train/daro_sac`)

```bash
python -m min_time.train --seeds 0 1 2 --workers 3          # ~1 h per seed on the CPU
python -m min_time.train --seed 0 --steps 20000 --tag smoke  # quick check
python -m min_time.evaluate --ckpt checkpoints/min_time/seed_0/best
python -m min_time.evaluate --ckpt checkpoints/min_time/seed_{0,1,2}/best \
    --baselines QoS-EPD "BA-EPD (full info)" "DARO (full info)"
```

Checkpoints: `checkpoints/min_time[/<tag>]/seed_<s>/{best,last}/` (agent.pt, agent.json,
config.json); logs `train_log.jsonl` (per episode) and `val_log.jsonl`. `best` is chosen
on a validation grid (SOH 1/0.9/0.8 × C 1/2/3 × 2 km × full / k = 1.1), feasibility first,
then the mean T/T_min.

`evaluate.py` runs SOH {1, 0.9, 0.8} × C {1, 2, 3} × {2, 5} km × {full, k = 1.25,
k = 1.05} and prints, per SOH, the completion rate, mission time, T/T_min
(T_min = L / 5 m/s), energy and the four constraint statistics. The comparison
controllers (QoS-EPD, BA-EPD, Lag-RLS, DA-Lag-RLS = DARO, with true SOC/SOH) run on the
same plant and seeds but optimise their own objectives, not the minimum time.
