# Experiment report: corrected validation (T-ASE P0)

- Code: commit `bc3ed62` on `tase-p0-fixes` (`logs/tase_p0_fixed/COMMIT`).
- Hardware: desktop x86, 20 logical cores, Python 3.14, 18 workers.
- Suite: 159 scenarios × 10 seeds, seed = 42 + 1000k + i, common random numbers.
- Evaluation configuration: `EVAL_CONFIG` (BMS observation, battery realism), unchanged from the paper.
- No parameter was tuned in this revision.

Commands:

```bash
bash logs/tase_p0_fixed/run.sh                          # main, ablation, soc0err, oracle
python -m evaluation.robust_aged_full --workers 18 --out logs/tase_p0_fixed/aged_full
python -m evaluation.planner_timing --every 8 --policies ... --out logs/tase_p0_fixed/timing.json
python -m evaluation.tase_report --inputs logs/tase_p0_fixed/main/raw.jsonl logs/tase_p0_fixed/oracle/raw.jsonl \
       --ref 'DA-Lag-RLS (w=16000)' --out logs/tase_p0_fixed/report_main.md
python -m evaluation.tase_report --inputs logs/tase_p0_fixed/ablation/raw.jsonl --ref 'DA-Lag-RLS (w=16000)' --out logs/tase_p0_fixed/report_ablation.md
python -m evaluation.tase_report --inputs logs/tase_p0_fixed/soc0err/raw.jsonl  --ref 'DA-Lag-RLS (w=16000)' --out logs/tase_p0_fixed/report_soc0err.md
python -m evaluation.degradation_sensitivity --inputs logs/tase_p0_fixed/main/raw.jsonl \
       --policies QoS-EPD BA-EPD BA-EPD+SOH SOH-Grid Lag-RLS 'DA-Lag-RLS (w=16000)' --out logs/tase_p0_fixed/degradation_sensitivity.md
python -m evaluation.soh_robustness 18
python figures/tase_pareto.py
python -m unittest unit_test.test_tase_p0 -v
```

Integrity:

- Every policy in main (10), ablation (16), soc0err (6) and oracle (1) has 1590 records, 159 scenarios, 0 duplicates and 0 missing.
- The baselines in the corrected main run reproduce `logs/paper/benchmark_events` exactly. Their −R, completion and time match the paper tables, because the fixes only touch DARO-family code paths and the logging.
- DARO itself changes in 2 of 1590 missions (fallback, P0-B1).

DARO denotes `DA-Lag-RLS (w=16000)` throughout. −R is the evaluation cost (lower is better).

Statistics:

- CIs are 95 % scenario-cluster bootstrap intervals, stratified by family (2000 resamples).
- "fw" means family-weighted: each of the 5 families has weight 1/5.

## Main comparison (`logs/tase_p0_fixed/report_main.md`)

| Method | −R | −R fw | Completion % | Success % | Time (completed) [min] | Energy [kJ] | Reserve violations % | QoS mean / p95 [%] | ΔSOH [ppm] |
|---|---|---|---|---|---|---|---|---|---|
| AS-MF | 2.167 | 1.935 | 97.1 | 56.2 | 31.16 | 31.78 | 43.8 | 0.00 / 0.00 | 33.18 |
| QoS-EPD | 0.555 | 0.501 | 100 | 93.5 | 24.29 | 28.13 | 5.7 | 1.00 / 3.19 | 30.47 |
| BA-EPD | 0.957 | 0.625 | 97.7 | 77.7 | 20.45 | 29.51 | 21.4 | 0.51 / 1.56 | 31.56 |
| BA-EPD+SOH | 0.613 | 0.485 | 100 | 82.6 | 21.05 | 29.32 | 16.1 | 0.66 / 2.19 | 31.42 |
| SOH-Grid (new) | 3.082 | 2.189 | 85.8 | 53.5 | 16.93 | 32.64 | 45.6 | 0.80 / 1.08 | 34.18 |
| Lag-RLS (w_D = 0) | 0.472 | 0.404 | 100 | 94.1 | 21.68 | 28.64 | 5.9 | 0.06 / 0.24 | 30.86 |
| **DARO** | **0.467** | **0.404** | 100 | 95.7 | 22.35 | 28.38 | 4.3 | 0.07 / 0.24 | 30.66 |
| DARO legacy fallback | 0.467 | 0.403 | 100 | 95.7 | 22.35 | 28.38 | 4.3 | 0.07 / 0.24 | 30.66 |
| Oracle (privileged) | 0.441 | 0.376 | 100 | 96.1 | 22.22 | 28.25 | 3.9 | 0.04 / 0.00 | 30.56 |

Success means: completed, no reserve violation, and QoS violation ≤ 5 %.

Paired Δ(−R) = other − DARO (positive means DARO is better):

| vs | Scenario-weighted [cluster CI] | iid CI (legacy method) | Family-weighted [cluster CI] | Δ time, both completed [min] |
|---|---|---|---|---|
| QoS-EPD | +0.088 [+0.072, +0.107] | [+0.082, +0.094] | +0.097 [+0.074, +0.121] | +1.94 (DARO faster) |
| BA-EPD | +0.490 [+0.235, +0.834] | [+0.395, +0.595] | +0.222 [+0.125, +0.345] | −1.74 (DARO slower) |
| BA-EPD+SOH | +0.146 [+0.108, +0.192] | [+0.131, +0.162] | +0.081 [+0.058, +0.105] | −1.29 |
| SOH-Grid | +2.615 [+2.041, +3.191] | [+2.377, +2.834] | +1.785 [+1.395, +2.211] | −4.89 |
| Lag-RLS | +0.006 [+0.004, +0.008] | [+0.005, +0.007] | **+0.001 [−0.002, +0.003]** | −0.67 |
| Oracle | −0.026 [−0.028, −0.023] | [−0.027, −0.025] | −0.028 [−0.031, −0.024] | −0.13 |

Per family (`logs/tase_p0_fixed/per_family_ci.md`):

- DARO is better than QoS-EPD, BA-EPD and BA-EPD+SOH in all 5 families. *switch* has 3 scenarios only, so its CI is not informative.
- Against Lag-RLS, DARO is:
  - better in tight (+0.006), combined (+0.007) and degradation (+0.006);
  - **worse** in switch (−0.015 [−0.025, −0.008]);
  - tied in mismatch.

## RQ1: does battery health matter for the decision?

- For rule-based control, yes. BA-EPD without SOH fails 2.3 % of missions (36 battery-limit failures) and violates the reserve in 21.4 % of missions. With the SOH (BA-EPD+SOH) it completes 100 % and violates in 16.1 %.
- For DARO, removing the SOH estimate costs +0.004 [−0.000, +0.010] overall, +0.005 [+0.000, +0.012] family-weighted. The cost is concentrated in *tight*, where −R goes from 0.480 to 0.505 and reserve violations go from 25.4 % to 26.2 %.
- In the *combined* family, removing the SOH estimate raises reserve violations from 0.8 % to 2.6 %, and in the soc0err run from 0.4 % to 3.1 %.
- Conclusion: SOH matters mainly when the energy margin is tight, and the effect on DARO's cost is small, because the energy price and the measured SOC already absorb most of the aging effect.

## RQ2: effectiveness

- DARO beats all rule-based baselines with cluster CIs excluding 0, both scenario- and family-weighted.
- The gain comes mainly from the following components (single-component ablations, `report_ablation.md`):

  | Component removed | Δ(−R) |
  |---|---|
  | complexity change detection | +0.072 [+0.063, +0.081] |
  | expected-QoS DVFS rule | +0.025 [+0.019, +0.031] |
  | RLS and probing | +0.054 [+0.030, +0.083] |
  | price itself (fixed λ = 0) | +0.009 [+0.003, +0.016] |
  | mode switch (architecture replacement) | +0.058 [+0.045, +0.075] |

- Components without a measurable effect:
  - loss factor η: +0.000;
  - degradation prices: +0.001;
  - degradation planner term: +0.001.
- Against the same controller without the degradation cost (Lag-RLS), the advantage is +0.006 scenario-weighted and **not significant family-weighted**.
- DARO is 0.026 worse than the hindsight Oracle, which knows the realized complexity trace and the true battery. The Oracle sets a bound on how much any causal planner could still gain, about 6 % of the cost.

## RQ3: SOH awareness (no SOH / estimated / ground-truth SOH)

Main suite (`report_ablation.md`):

| Variant | −R | −R fw | Reserve violations % | Tight −R |
|---|---|---|---|---|
| DARO w/o SOH est (SOH ≡ 1) | 0.471 | 0.409 | 5.5 | 0.505 |
| DARO (estimated SOH) | 0.467 | 0.404 | 4.3 | 0.480 |
| DARO GT-SOH | 0.466 | 0.403 | 3.9 | 0.476 |
| DARO full info (true SOC + SOH) | 0.466 | 0.402 | 3.9 | 0.476 |

Reserve violations in combined: 2.6 % without SOH, 0.8 % estimated, 0.2 % GT. In the tight family, the estimator recovers 86 % of the GT-SOH gain, computed as (0.505 − 0.480) / (0.505 − 0.476). The true SOC adds nothing on top of the true SOH.

BMS SOC0 error ±2 % (uniform per mission; `report_soc0err.md`):

| Variant | −R | −R fw | Completion % | Reserve violations % |
|---|---|---|---|---|
| DARO | 0.473 | 0.409 | 100 | 4.1 |
| DARO w/o SOH est | 0.478 | 0.414 | 100 | 5.7 |
| DARO GT-SOH | 0.482 | 0.420 | 100 | 4.5 |
| Lag-RLS | 0.481 | 0.412 | 100 | 6.4 |
| BA-EPD+SOH | 0.616 | 0.490 | 100 | 14.6 |

- With a wrong SOC0, the *true* SOH is inconsistent with the biased SOC. GT-SOH is then worse than the estimate (+0.009 [+0.002, +0.020]), because the estimator absorbs part of the SOC bias.
- An SOC0 overestimate of +2 % makes the k = 0.9 tight missions infeasible for every method. All of them complete in budget mode with QoS violation up to 99.4 % of the mission. This is the designed "completion first" behaviour, but it shows that a BMS SOC error of 2 % already removes the QoS guarantee in tight missions.

Open-loop estimator stress test (`logs/tase_p0_fixed/soh_estimator/report.md`; error = estimate − truth):

- At low SOC0: |error| ≤ 0.01 for SOH ≥ 0.7.
- At full charge: convergence in 1/4 runs at SOH 0.8.
- SOC0 −2 % at low SOC0: +0.085, i.e. overestimate, the unsafe direction.
- R0 ×1.3 with OCV −20 mV at full charge: −0.11 to −0.20 (conservative).
- True SOH 0.65 is below the grid floor of 0.7.

### Aged battery, full charge, long missions (new family `aged_full`; `logs/tase_p0_fixed/report_aged_full.md`)

Setup:

- SOC0 = 1, true SOH ∈ {1.0, 0.9, 0.8}, c ∈ {1, 2, 3}.
- Distance 31–46 km, chosen so that the energy-optimal mission exactly uses the energy above the reserve (k = 1).
- 5 seeds (base 7000, disjoint from the main suite); 45 missions per method.
- This family was designed before running it, as the hardest case for SOH estimation, and nothing was tuned on it.

| Method | −R | Completion % | Reserve violations % | QoS mean [%] | Missions with QoS > 5 % | Budget-mode missions % | ΔSOH [ppm] |
|---|---|---|---|---|---|---|---|
| QoS-EPD | **0.306** | 100 | 0.0 | 0.90 | 0 % | – | 497 |
| BA-EPD | 3.829 | 77.8 | 44.4 | 0.50 | 0 % | – | 549 |
| BA-EPD+SOH | 0.562 | 100 | 6.7 | 8.68 | 26.7 % | – | 519 |
| SOH-Grid | 5.372 | 80.0 | 97.8 | 18.97 | 62.2 % | 84.4 | 591 |
| Lag-RLS | 0.588 | 100 | 8.9 | 10.58 | 40.0 % | 48.9 | 518 |
| **DARO (estimated SOH)** | 0.567 | 100 | 0.0 | 9.45 | 37.8 % | 55.6 | 497 |
| DARO w/o SOH est | 0.314 | 100 | 0.0 | 1.76 | 11.1 % | 15.6 | 502 |
| DARO GT-SOH | 0.342 | 100 | 0.0 | 2.56 | 17.8 % | 22.2 | 502 |

Paired Δ(−R) vs DARO (cluster CI over 9 scenarios):

| vs | Δ(−R) | Reading |
|---|---|---|
| QoS-EPD | −0.261 [−0.493, −0.043] | QoS-EPD is **better** |
| DARO w/o SOH est | −0.254 [−0.461, −0.089] | the no-estimate variant is **better** |
| GT-SOH | −0.225 [−0.380, −0.087] | GT-SOH is **better** |
| BA-EPD+SOH | −0.005 [−0.110, +0.074] | tied |
| Lag-RLS | +0.021 [−0.037, +0.078] | tied |

**Negative result (new issue P0-G5).** In this family the on-line SOH estimate *hurts* DARO.

- Mission trace, `soh0.80_c2_k1`, seed 0:
  - About 15 min after the start the estimate falls to the grid floor of 0.70, i.e. it underestimates by 0.10.
  - It recovers to 0.80 only after about 2.7 h.
  - Until then the planner predicts infeasibility and stays in budget mode (403 of 1175 plans), with 34 % QoS violation.
  - With the true SOH the same mission has 0 budget plans and 0 % QoS violation.
- The degradation affects every method that uses the estimate (BA-EPD+SOH, Lag-RLS, DARO) at SOH 0.8 c1/c2 and SOH 0.9 c2.
- A second, SOH-independent mechanism appears at SOH 1.0, c = 2, where GT-SOH has the identical trace:
  - With no energy margin (k = 1), the planner raises the speed late in the mission (3.34 m/s at about 3 h).
  - It then predicts infeasibility and spends the last about 45 min in budget mode.
- The fixed energy-optimal rule (QoS-EPD) avoids both effects.
- Constraint safety holds in every case: 100 % completion and 0 % reserve violations for every DARO variant. The failure mode is QoS loss, caused by a conservative SOH estimate.
- Not fixed in this revision. A proper fix needs a redesign, which must be validated on a disjoint suite, not on this family. Options:
  - an uncertainty-aware SOH estimate that is held at its prior until the OCV slope makes it identifiable;
  - or a hysteresis or minimum-margin rule before entering budget mode.

## RQ4: degradation objective

- w_D sweep, main log:

  | w_D | −R | ΔSOH [ppm] | Time [min] | Reserve violations % |
  |---|---|---|---|---|
  | 0 | 0.472 | 30.86 | 21.68 | 5.9 |
  | 1000 | 0.471 | 30.85 | 21.72 | 5.8 |
  | 4000 | 0.468 | 30.80 | 21.84 | 5.5 |
  | 16000 | 0.467 | 30.66 | 22.35 | 4.3 |

  The cost improves slightly with w_D. The improvement comes from fewer reserve violations, not from J_DA.
- Model dependence (`degradation_sensitivity.md`): ΔSOH recomputed under 7 aging models.

  | Model | DARO vs Lag-RLS | DARO vs QoS-EPD | DARO vs BA-EPD+SOH |
  |---|---|---|---|
  | Xu (controller's model) | −0.62 % [−0.73, −0.52] | +0.55 % [+0.39, +0.70] | −1.92 % [−2.39, −1.52] |
  | Wöhler b = 1.0 / 1.5 / 2.0 | −0.91 / −1.32 / −1.55 % | +0.89 / +1.23 / +1.20 % | −2.65 / −3.87 / −4.74 % |
  | σ-stress 0 / ×2 | −0.68 / −0.56 % | +0.61 / +0.49 % | −2.13 / −1.71 % |
  | Full recharge to 100 % | −0.42 % | +0.39 % | −1.47 % |

  All CIs exclude 0. The recomputation agrees with the logged Xu values within 1.1–2.4 %.
- Conclusion:
  - The sign of the degradation benefit is model-robust, but its size is small: 0.4–1.6 % vs Lag-RLS, bought with 0.67 min longer missions.
  - QoS-EPD always degrades the battery less than DARO.
  - Lifetime claims must be labelled "model-predicted". No cycling validation exists (blocked).

## RQ5: trade-offs (Pareto)

Figure `figures/pdf/tase_pareto.pdf` plots family-weighted means of time (completed missions) against each of: reserve violations, energy, QoS violation, ΔSOH. Data: `logs/tase_p0_fixed/pareto_summary.json`.

| Method | Time [min] | Reserve violations % | Energy [kJ] | QoS [%] | ΔSOH [ppm] |
|---|---|---|---|---|---|
| SOH-Grid | 14.4 | 31.0 | 27.4 | 1.16 | 38.0 |
| BA-EPD | 17.4 | 14.0 | 24.4 | 1.51 | 34.8 |
| BA-EPD+SOH | 17.8 | 10.2 | 24.2 | 1.59 | 34.7 |
| Lag-RLS | 18.2 | 6.8 | 23.9 | 0.37 | 34.4 |
| Oracle | 18.9 | 5.0 | 23.5 | 0.43 | 34.0 |
| **DARO** | 18.9 | 5.2 | 23.7 | 0.39 | 34.2 |
| QoS-EPD | 20.8 | 5.7 | 23.4 | 1.88 | 33.9 |

- DARO is not dominant: Lag-RLS is faster, and QoS-EPD uses less energy and degrades the battery less.
- DARO is, however, nearly co-located with the hindsight Oracle in every panel.
- BA-EPD, BA-EPD+SOH and SOH-Grid buy their speed with large reserve violations.
- SOH-Grid shows the failure mode of a greedy same-information rule. It drives at the predicted energy boundary while the SOH estimate is still at its prior, which gives 45.6 % reserve violations and 14.2 % battery-limit failures (traced in `P0_ISSUES.md` P0-H1).

## RQ6: computational cost (`logs/tase_p0_fixed/timing.json`)

Setup:

- Single process on an idle desktop x86 CPU (load average about 2 at the start).
- Every 8th scenario, seed 0: 20 missions, 20–26 k control steps per method.
- Wall-clock time of `select_action`, including the estimators.
- Control period 1 s.

| Method | Mean [ms] | Median | p95 | p99 | Max | Planner call: mean / p99 [ms] | Plans per step | Deadline misses (> 1000 ms) |
|---|---|---|---|---|---|---|---|---|
| DARO (T_p = 10 s) | 1.06 | 0.84 | 3.40 | 3.53 | 135.1* | 2.63 / 2.80 | 0.10 | 0 |
| Lag-RLS | 0.99 | 0.85 | 2.69 | 2.76 | 9.3 | 1.85 / 1.97 | 0.10 | 0 |
| DARO T_p = 1 s | 3.33 | 3.36 | 3.50 | 3.66 | 15.8 | 2.54 / 2.78 | 1.00 | 0 |
| SOH-Grid | 0.81 | 0.85 | 1.16 | 1.29 | 8.2 | – | – | 0 |
| BA-EPD+SOH | 0.60 | 0.59 | 1.03 | 1.20 | 3.7 | – | – | 0 |

\* A single outlier that appeared in both runs, the second one on the idle machine. It is not attributed: most likely first-call warm-up or garbage collection. It is still 7× below the control period.

- The degradation term adds 0.8 ms per planner call (2.63 vs 1.85 ms).
- The paper's 1.95 ms mean came from 18 parallel workers. Use the single-process value of 1.06 ms instead.
- **Embedded timing is blocked.** There are no TX2 measurements. A rough rule of thumb is that an ARM Cortex-A57 is about 5–10× slower in single-threaded NumPy code. That would put the p99 at about 18–35 ms, well within a 1 s period, but this is an estimate, not a measurement, and must not be reported as one.

## Reproducibility and blocked items

- Raw data: `logs/tase_p0_fixed/{main,ablation,soc0err,oracle,aged_full}/raw.jsonl`. Each record carries the separated metrics, the failure reason and the planner diagnostics.
- Tests: `unit_test/test_tase_p0.py`, 14 tests, all pass.
- **Blocked**:
  - TX2/embedded timing and HIL runs (hardware);
  - a measured OCV at several SOH levels (lab measurement);
  - aging validation at the mission's DoD and C-rate (cycling data);
  - a disjoint validation suite for w_D (possible, but deliberately not run as a post-hoc selection).
