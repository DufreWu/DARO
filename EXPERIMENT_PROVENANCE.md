# Experiment provenance manifest (DARO, T-ASE revision)

Branch `tase-p0-fixes`. Historical results under `logs/paper/` are unchanged; corrected results are in
`logs/tase_p0_fixed/` (code commit in `logs/tase_p0_fixed/COMMIT`).

## 1. Experiment type: summary

| Type | Used in the manuscript? | Evidence |
|---|---|---|
| (a) Python model simulation (`envs/robot_env.py`) | **Yes. Every figure and table in Sections III–V comes from it.** | `evaluation/benchmark.py`, `figures/*.py`, `figures/*.ipynb` |
| (b) Hardware-in-the-loop (Jetson TX2 + Isaac Sim, `ros2_isaacsim/`) | **No** | The code exists. The only log, `logs/hil/sil_medium_c2/runs.jsonl`, holds 2 records with `"tx2": false`, i.e. software-in-the-loop. There are no TX2 agent logs, ROS bags or INA3221 power traces. The manuscript makes no HIL claim, and it must not make one. |
| (c) Physical measurements | Indirectly, as model parameters only | (i) Public LiPo aging dataset (`battery_model/LiPo_dataset`): ECM and aging-scale fit. (ii) Two pack discharge curves (`battery_model/real_battery_discharge/battery_voltage.csv`). The script that uses them describes them as *loaded* discharge curves digitized from a screenshot, and the aged curve's SOH = 0.85 as a "demonstration mapping". (iii) TX2 throughput and power: values digitized from figures of earlier work, hard-coded in `envs/robot_env.py` (see the comments at the `COMP_TABLE_*` / event tables). No raw TX2 measurements are in the repository. |

**Consequence for the text.** Call the evaluation "simulation with models fitted to measured or
digitized data". Do not call it HIL or "experiments". All decision times are desktop CPU
measurements; no embedded timing exists.

## 2. Benchmark suite (all main results)

- Suite: `envs/scenarios.py::build_suite`, 5 families, 159 scenarios: tight 24, switch 3, mismatch 15, combined 90, degradation 27.
- Seeds: 10 per scenario, `seed = 42 + 1000·k + i` (k = scenario index, i = 0…9). Every method uses the same seed. The seeded stream fixes the per-episode cell variation, BMS gain error, sensor noise, complexity jitter and switching, so the comparison is paired (common random numbers).
- Configuration: `envs/test_env.py::EVAL_CONFIG`, `battery_obs='bms'`, `battery_realism=True` (15 mV voltage noise, 1 % current noise, ±1 % BMS gain error, per-episode R0 ×U(0.8,1.3), OCV offset ±20 mV, OCV-aging shape ×U(0.7,1.3)). Policy overrides are in `evaluation/benchmark.py::POLICIES`.
- Integrity: every log used by the paper has 1590 records per policy, 0 duplicates and 0 missing (scenario, seed) pairs (`evaluation/tase_report.py`, Integrity section). Older directories (`benchmark`, `benchmark_dvfs`, `benchmark_qos5`, `benchmark_td*`, `benchmark_thr`, `val_probe_eta`) use the retired 168-scenario suite (with `nominal`, and `tight_mismatch` as the old name of combined). The paper does not use them.
- Reproducibility check: the current code reproduces `logs/paper/benchmark_events` bit-exactly for the tested episodes (`unit_test/test_tase_p0.py::LegacyReproduction`). `DA-Lag-RLS (w=16000)` in `benchmark_tp` is identical to `benchmark_events`.

## 3. Item-by-item manifest

| Manuscript item | Type | Generating script | Raw data | Configuration / seeds | Data version |
|---|---|---|---|---|---|
| Fig. motivation_endurance | (a) | `figures/motivation_5.ipynb` | computed inline; no cache, no saved output | EVAL_CONFIG, c = 2 | PDF dated Dec 1. The text numbers cannot be checked without a re-run (P1). |
| Fig. motivation_distance + text | (a) | `figures/motivation_1.ipynb` | `figures/data/motivation_1_distance.pkl` | SOC0 = 0.33, c = 2 | Longest-mission distances match. The 5 m/s limits and the 10 km speed ranges in the text do not match the cache (P1, re-derive). |
| Fig. motivation_config | (a) | `figures/motivation_3.ipynb` | `figures/data/motivation_3_missions.pkl` | 10 km, SOC0 = 0.33 | matches |
| Fig. lag_rls_structure | diagram | `figures/lag_rls_structure.py` | – | – | – |
| Tab. battery_parameter | (c) offline fit | `battery_model/fit_pulse_rc.py`, `parameter_fitting.py` | `battery_model/pulse_rc_fit.json`, `lipo_fit_parameters.json` | train cells 1, 2; validation cell 3 | k_cyc = 7.08·10⁻⁴ is the normalized form of the code's 12.03 (S̃_δ = S_δ/17000). Validation-cell fade RMSE 6.7 pp (R² = 0.46) is not reported in the paper (P0-G). |
| Setup paragraph (TX2 power/throughput) | (c) digitized | constants in `envs/robot_env.py` | `figures/data/throughput_high_complexity.csv` | – | no raw TX2 data (P1) |
| Tab. scenarios, "159 × 10 = 1590" | (a) | `envs/scenarios.py` | `logs/paper/benchmark_events/raw.jsonl` | as above | verified |
| Fig. exp_overall, Tab. return, Tab. metrics, Fig. exp_tradeoff | (a) | `figures/exp_results.ipynb` (RUN = 'benchmark_events') | `logs/paper/benchmark_events/raw.jsonl` | `python -m evaluation.benchmark --episodes 10 --out logs/paper/benchmark_events` (21 policies, 18 workers) | reproduced. Decision time measured with 18 parallel workers. |
| Tab. weights | (a) | `evaluation/weight_sensitivity.py`, `logs/paper/weights/run.sh` | `logs/paper/weights/*/raw.jsonl` | `--set w_*=…`; 5 policies × 1590 | commit 0e48a34 |
| Fig. exp_aging | (a) | `figures/exp_results.ipynb` | `benchmark_events` | degradation family, 27 × 10 | reproduced |
| Fig. exp_longterm | (a), model-predicted aging | `figures/exp_results.ipynb`, `evaluation/lifetime.py` | `benchmark_events` | w_D ∈ {0, 1000, 4000, 16000} | The same Xu model is used by the controller and by the evaluation (P0-G). |
| Fig. exp_ablation, exp_ablation_soh | (a) | `figures/exp_results.ipynb` | `logs/paper/benchmark_ablation_daro/raw.jsonl` + `benchmark_events` | 12 variants × 1590 | "w/o λ" is not a single-component ablation (P0-D) |
| Fig. exp_tp | (a) | `figures/exp_tp.py` | `logs/paper/benchmark_tp/raw.jsonl`, `timing.json` | T_p ∈ {1, 2, 5, 10, 20, 30, 60, ∞}; timing: every 8th scenario, 1 seed, single process | desktop timing |
| Computational cost | (a), desktop | `evaluation/benchmark.py` (`decision_us`); `evaluation/planner_timing.py` | `benchmark_events`; `logs/tase_p0_fixed/timing.json` | – | no TX2 timing (**blocked**) |

## 4. Corrected results (this revision)

| Run | Command | Raw data | Report |
|---|---|---|---|
| Main comparison (incl. SOH-Grid, legacy-fallback DARO, w_D sweep) | `logs/tase_p0_fixed/run.sh` (section "main") | `logs/tase_p0_fixed/main/raw.jsonl` | `logs/tase_p0_fixed/report_main.md` |
| Ablations (single-component and architecture replacements, T_p = 1 / ∞) | section "ablation" | `logs/tase_p0_fixed/ablation/raw.jsonl` | `logs/tase_p0_fixed/report_ablation.md` |
| BMS SOC0 error ±2 % (robustness) | section "soc0err", `--set bms_soc0_err=0.02` | `logs/tase_p0_fixed/soc0err/raw.jsonl` | `logs/tase_p0_fixed/report_soc0err.md` |
| Hindsight oracle (privileged reference) | section "oracle" | `logs/tase_p0_fixed/oracle/raw.jsonl` | in `report_main.md` |
| SOH-estimator robustness | `python -m evaluation.soh_robustness 18` | `logs/tase_p0_fixed/soh_estimator/rows.json` | `logs/tase_p0_fixed/soh_estimator/report.md` |
| Decision-time distribution | `python -m evaluation.planner_timing --every 8 --policies … --out logs/tase_p0_fixed/timing.json` | `logs/tase_p0_fixed/timing.json` | `EXPERIMENT_REPORT.md` |
| Aged / full-charge / long-mission family (9 scenarios × 5 seeds, base seed 7000) | `python -m evaluation.robust_aged_full --workers 18 --out logs/tase_p0_fixed/aged_full` | `logs/tase_p0_fixed/aged_full/raw.jsonl` | `logs/tase_p0_fixed/report_aged_full.md` |
| Per-family cluster CIs | inline script (documented in the file header) using `tase_report._cluster_boot` | `main/raw.jsonl` | `logs/tase_p0_fixed/per_family_ci.md` |
| Degradation-model sensitivity | `python -m evaluation.degradation_sensitivity --inputs logs/tase_p0_fixed/main/raw.jsonl --policies …` | `main/raw.jsonl` | `logs/tase_p0_fixed/degradation_sensitivity.md` |
| Pareto figure (RQ5) | `python figures/tase_pareto.py` | `main`, `oracle` | `figures/pdf/tase_pareto.pdf`, `logs/tase_p0_fixed/pareto_summary.json` |
| Legacy re-analysis (cluster CIs, family weighting) | `python -m evaluation.tase_report --inputs logs/paper/benchmark_events/raw.jsonl …` | – | `logs/tase_p0_fixed/legacy_reanalysis/report_events.md` |

Hardware for every run: one desktop x86 CPU (20 logical cores), Python 3.14, NumPy, 18 worker processes for benchmarks, a single process for timing.
