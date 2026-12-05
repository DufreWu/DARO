# P0 issues: DARO T-ASE revision

Branch `tase-p0-fixes`, code commit `bc3ed62` (fixes) on top of `0e48a34` (pre-audit baseline).
Corrected results are in `logs/tase_p0_fixed/`. Historical logs in `logs/paper/` are unchanged.
Regression tests: `python -m unittest unit_test.test_tase_p0 -v` (14 tests, all pass, about 40 s).

How the statuses are used:

- **Fixed**: code or analysis is corrected and validated.
- **Fixed (text)**: the claim has to change in the manuscript; the evidence is provided and the edit is drafted in `MANUSCRIPT_CHANGES.md`.
- **Blocked**: hardware or measured data are needed that are not in the repository.
- **Open-limitation**: a scientific limitation that cannot be removed in simulation; it must be stated.

Severity:

- **critical**: invalidates a claim as written.
- **major**: changes a number or interpretation.
- **moderate**: reporting or rigour issue.

Summary:

| ID | Area | Severity | Status | One line |
|---|---|---|---|---|
| P0-A1 | Provenance / HIL | critical | Fixed (text) + Blocked | Every result is Python simulation. No HIL or TX2 run data exist. |
| P0-A2 | Provenance / timing | major | Blocked | All decision times are desktop CPU times; there is no embedded timing. |
| P0-A3 | Provenance / data | major | Fixed (text) | The TX2 power/throughput tables and the OCV curves are digitized from figures or a screenshot. |
| P0-B1 | Math vs code | major | Fixed | The paper says "no feasible λ → budget mode". The code drove λ = 10³ through an η-free BA-EPD check. |
| P0-B2 | Math vs code | moderate | Fixed (text) | The paper gives ε = 5 % in the depletion constraint; the code uses 1 % (5 % is used only for the reserve-shortfall term). |
| P0-B3 | Math vs code | major | Fixed | λ was selected with frozen degradation prices; after re-linearisation the executed λ could be infeasible. |
| P0-B4 | Math vs code / claims | critical | Fixed (text) | The SOC constraint is stated as a hard constraint and the decomposition as optimal. The code enforces only a predicted constraint with margins and gives no guarantee. |
| P0-C1 | Evaluation objective | major | Fixed | DARO optimises J_DA but is evaluated on −R = J − progress bonus. J_DA, the J terms, success and failure reasons were not logged separately. |
| P0-C2 | Evaluation objective / tuning | major | Open-limitation | w_D = 16000 and the J weights were chosen on the same 159-scenario suite that is used for testing. |
| P0-D1 | Ablation | critical | Fixed | "w/o λ" swaps out four components at once (price, expected-QoS DVFS rule, η, degradation prices). |
| P0-D2 | Ablation | major | Fixed | "w/o RLS" also disables speed probing; "full info" also gives the true SOC. Neither isolates its component. |
| P0-D3 | Ablation | major | Fixed | The degradation prices μ and the planner degradation term had no separate ablation. |
| P0-E1 | Constraint satisfaction | critical | Fixed + Open-limitation | 4.3 % of DARO missions end below the reserve, and none fail at the cutoff. Without a guarantee this is a soft constraint and must be reported as such. |
| P0-E2 | Infeasibility handling | major | Fixed | Infeasible plans were neither counted nor reported. Now `diag.infeasible_plans`, `budget_plans` and `budget_steps` are logged. |
| P0-F1 | Statistics | critical | Fixed | Bootstrap CIs resampled missions iid, although 10 seeds of one scenario are correlated. Cluster CIs are 2–3× wider. |
| P0-F2 | Statistics / weighting | major | Fixed | The "All" column is 57 % combined family. Family-weighted means make DARO vs Lag-RLS not significant. |
| P0-F3 | Metrics | major | Fixed | Mission time was averaged over completed and failed missions. Paired time on commonly completed and commonly successful missions is now reported. |
| P0-G1 | Battery model | critical | Blocked + Fixed (text) | The OCV is a loaded discharge curve digitized from a screenshot; the SOH = 0.85 curve is a demonstration mapping. |
| P0-G2 | Aging model | critical | Fixed (analysis) + Open-limitation | The controller and the evaluation use the same Xu model, so the lifetime gain is circular. |
| P0-G3 | Aging fit | major | Fixed (text) + Blocked | k_cyc is fitted on 2 cells whose fade differs 4.4×. The validation cell has RMSE 6.7 pp and R² = 0.46, which the paper does not report. |
| P0-G4 | SOH estimator | major | Fixed (analysis) | The SOH estimator was evaluated only where it is easy (low SOC0, exact BMS SOC0). It fails at full charge and is biased by ±8 pp under ±2 % SOC0 error. |
| P0-G5 | SOH estimator (closed loop) | critical | Open (found, not fixed) | On aged, fully charged, long missions the conservative SOH estimate pushes DARO into budget mode. QoS-EPD and the no-estimate DARO variant are significantly better there. |
| P0-H1 | Baselines | major | Fixed | There was no same-information alternative with a different decision rule. SOH-Grid was added, and Lag-RLS (DARO with w_D = 0) is identified as the critical comparator. |
| P0-H2 | Baselines | moderate | Fixed | DARO had privileged-information variants, but there was no GT-SOH reference that isolates the SOH estimator. |

---

## P0-A1: Experiments are simulation only; no HIL

- **Priority / severity**: P0 / critical.
- **Location**:
  - `ros2_isaacsim/` holds code only.
  - `logs/hil/sil_medium_c2/runs.jsonl` holds 2 records with `"tx2": false`.
  - `paper/experiments.tex:23` reads "fitted to measurements of the on-board NVIDIA Jetson TX2".
- **Equation**: n/a.
- **Root cause**: an HIL pipeline exists in the repository but was never run with the TX2 in the loop. Every figure and table comes from `envs/robot_env.py`.
- **Evidence**: `EXPERIMENT_PROVENANCE.md` §1 and §3, the item-by-item manifest.
- **Solution**:
  - Call every result "simulation with models fitted to published or digitized measurements".
  - Remove or avoid any wording that suggests experiments on hardware.
  - State in the Note to Practitioners and in the Limitations that hardware validation is future work.
- **Fix**: `EXPERIMENT_PROVENANCE.md`; text edits in `MANUSCRIPT_CHANGES.md` §Experiments and §Limitations.
- **Validation**: a manuscript grep for "hardware", "HIL", "experiment", "measured" (checklist in `MANUSCRIPT_CHANGES.md`).
- **Limitations**: an HIL or field run needs the TX2, the rover and power instrumentation.
- **Status**: Fixed (text) / **Blocked** (actual HIL).

## P0-A2: Embedded timing is missing

- **Severity**: major.
- **Location**:
  - `paper/experiments.tex:232`: 1.95 ms, measured with 18 parallel worker processes.
  - `paper/experiments.tex:540`: 1.05 ms / 3.15 ms, single process.
- **Root cause**: two desktop timing setups are mixed, and none comes from the target computer.
- **Fix**:
  - `evaluation/planner_timing.py` now reports mean, median, p95, p99 and max over all steps, plus the planner-step p99 and deadline misses for a 1 s control period.
  - It runs in a single process on an idle machine and writes `logs/tase_p0_fixed/timing.json`.
- **Validation**: `EXPERIMENT_REPORT.md` §RQ6.
- **Limitations**: the numbers are for a desktop x86 CPU. TX2 (ARM A57) execution times are not available. As a rough guide, A57 cores are slower by about 5–10× in single-threaded NumPy, but this is a rule of thumb, not a measurement.
- **Status**: Fixed (desktop) / **Blocked** (embedded).

## P0-A3: Digitized data

- **Severity**: major.
- **Location**:
  - `envs/robot_env.py`: the `COMP_TABLE_*` / event tables are digitized from figures of earlier work.
  - `battery_model/real_battery_discharge/battery_voltage.csv`: digitized from a screenshot, and it is a loaded curve.
- **Fix**: disclose in the Setup section and in the parameter table caption (`MANUSCRIPT_CHANGES.md`).
- **Status**: Fixed (text).

## P0-B1: Infeasibility fallback inconsistent with paper and with own prediction

- **Severity**: major.
- **Location**:
  - `methods/lag_rls.py:322` (`_fallback`, new).
  - Old code: the two fallback sites in `_plan_lag` / `_plan_cost` called `BatteryAwareEPD._plan`.
- **Equation**: `paper/method.tex:433–437`: "If no λ ∈ Λ is feasible … the controller switches to a budget mode that keeps the energy within E_av(·; SOC_f)".
- **Root cause**: the old fallback reused BA-EPD's planner. BA-EPD checks feasibility without η, so it often answered "optimal" and returned λ = 10³ (energy-optimal driving at full QoS). DARO's own η-consistent prediction for that trajectory crossed the cutoff, so the documented budget mode was never entered.
- **Evidence**: regression test `PlannerFeasibility` failed on `tight/soh0.80_c3_k0.9` (15 plans at λ = 10³ with a predicted cutoff crossing).
- **Solution**: an η-consistent fallback. It computes the budget `E_av(SOC_f) / (η (1+ε_last) d)`, maximises the throughput ratio within that budget, and returns mode `budget`. The legacy behaviour stays available as `lag_fallback='legacy'` ("DARO legacy fallback").
- **Fix**: `methods/lag_rls.py:109, 322–352`; `diag` counters.
- **Validation**:
  - Tests `Fallback.test_infeasible_plan_enters_budget_mode` and `PlannerFeasibility`.
  - Full benchmark: the corrected and legacy fallbacks differ in **2 of 1590 missions** (`tight/soh0.80_c3_k0.9#0`, `combined/rough_v3x2_soh0.80_c3_k1#4`).
  - In both missions the corrected version has **more** QoS violation (7.7 % vs 0.1 %; 0.3 % vs 0.0 %) and the same minimum SOC. The mean difference is −0.000 [−0.000, +0.000].
- **Limitations**:
  - The fix makes the code do what the paper says. It does not improve the results.
  - The legacy behaviour happened to work because the energy prediction is conservative.
  - Both versions violate the reserve in mission #0. Either version may be reported, as long as the text describes the version that was run.
- **Status**: Fixed.

## P0-B2: ε mismatch

- **Location**:
  - `paper/method.tex:410–411`: ε = 5 %.
  - Code: `last_safety = 0.01` in the depletion constraint against SOC_f = 2.5 %. `safety = 0.05` is used only in the reserve-shortfall prediction.
- **Fix**: text. Write ε_f = 1 % for the constraint against SOC_f and ε_r = 5 % for the reserve term. No code change, because changing the code would change all results.
- **Status**: Fixed (text).

## P0-B3: Re-linearised degradation prices could make the executed λ infeasible

- **Location**:
  - `methods/degradation_aware.py:146` (`_feasible_after_relin`), and its use in `_plan_cost` and in the tier `_plan_lag`.
  - The old code selected λ, then updated μ_E and μ_t at that λ (forward difference), then executed with the updated prices. The feasibility check had used the old prices.
- **Root cause**: the price update changes the schedule after the check.
- **Fix**: after re-linearisation, take the smallest λ' ≥ λ that is feasible under the updated prices (counted as `relin_fix`). If none exists, use the budget fallback (`relin_budget`).
- **Validation**: test `PlannerFeasibility`. In the full benchmark `relin_fix` = 0 and `relin_budget` = 0 in all 1590 DARO missions, so the issue was latent in this suite.
- **Status**: Fixed.

## P0-B4: Claims of hard constraint and optimality

- **Location**:
  - `paper/method.tex:240–243`: "s.t. SOC_t ≥ SOC_cut", stated as a hard constraint.
  - `paper/method.tex:270–281`: Hamiltonian decoupling, presented as optimal.
- **Root cause**: the decomposition is exact only for constant complexity, a deterministic plant, a convex cost per metre and a continuous λ. None of these holds:
  - complexity is switched;
  - λ comes from a 15-point grid;
  - the reserve penalty is non-convex;
  - SOC and SOH are estimated.
- **Evidence**: 4.3 % of DARO missions violate the reserve (main log). The planner has a deterministic, predicted constraint with margins ε, and there is no chance-constraint or robust guarantee.
- **Fix**: text. Present the method as an ECMS-type **approximation** that is motivated by the Lagrangian decomposition. Drop any optimality or guarantee wording. Call the SOC condition a *predicted* constraint with a fallback, and report the empirical violation rate. Draft in `MANUSCRIPT_CHANGES.md` §Formulation and §Method.
- **Status**: Fixed (text).

## P0-C1: Evaluation objective and metrics not separated

- **Location**: `evaluation/metrics.py:55` (`separated_metrics`).
- **Root cause**: only `return` was logged. The legacy return is R = 2·d/L + (2 if completed else −10) − J_exec, so a reader could not separate progress, terminal bonus, time, energy, QoS and reserve.
- **Fix**: every mission now logs
  - `j_time`, `j_energy`, `j_qos`, `j_reserve`, `j_exec`;
  - `j_da = j_exec + 16000·ΔSOH/(1−SOH_EOL)`;
  - `fail_reason`, `reserve_short`, `min_soc`, `qos_depth_mean`, `qos_viol_max_run_s`;
  - `ok_all` (completed, no reserve violation, QoS ≤ 5 %).
- **Validation**:
  - Test `SeparatedMetrics.test_return_decomposition` checks R = 2d/L + term − J_exec to 1e-9.
  - `LegacyReproduction`: the returns are bit-exact with `logs/paper/benchmark_events`.
- **Status**: Fixed.

## P0-C2: Hyper-parameters selected on the test suite

- **Location**: `logs/paper/weights/`, the w_D sweep {0, 1000, 4000, 16000} in `benchmark_events`.
- **Root cause**: no separate validation suite exists.
- **Evidence**:
  - The w_D sweep and the J weights were chosen by looking at the same 1590 missions that are reported.
  - The degradation term is 16000 × 30.66·10⁻⁶ / 0.2 ≈ 2.45 per mission, compared with J_exec ≈ 4.47. So w_D is not a small regulariser.
- **Mitigation applied**:
  - No parameter was changed in this revision.
  - The full w_D sweep and the weight-sensitivity table (tab:weights) are reported.
  - The DARO vs Lag-RLS difference is not significant under family weighting, so no claim rests on the tuned w_D.
- **What remains**: state in the paper that w_D was set from a sweep on the evaluation suite. Ideally, select it on a disjoint seed set (seeds 42+1000k+i with i ≥ 10), which was not done here to avoid post-hoc changes.
- **Status**: Open-limitation (disclosed).

## P0-D1: "w/o λ" is not an ablation of λ

- **Location**: `evaluation/benchmark.py:73` (`lag_lambda=False`). This switches to BA-EPD-style fixed modes and so also removes the expected-QoS DVFS rule, η and the degradation prices.
- **Fix**:
  - The variant is relabelled "mode switch (architecture replacement)".
  - Two variants were added:
    - `DARO fixed lambda=0` (`lag_lambda_fixed=0`): all other components stay active.
    - `DARO tier select`.
  - Test `AblationIsolation.test_fixed_lambda_keeps_others` checks that μ > 0, the planner runs, RLS is active and the SOH estimate is used, with λ ≡ 0. `test_mode_switch_is_architecture_replacement` checks μ ≡ 0.
- **Validation** (`report_ablation.md`, cluster CI, scenario-weighted):

  | Variant | Δ(−R) | Note |
  |---|---|---|
  | fixed λ = 0 | +0.009 [+0.003, +0.016] | the price alone |
  | mode switch | +0.058 [+0.045, +0.075] | |

  The paper's "λ is worth +0.059" therefore mostly measures the other three components. The price itself is worth about +0.009, and it lowers reserve violations from 6.3 % to 4.3 %.
- **Status**: Fixed.

## P0-D2: "w/o RLS" and "full info" are confounded

- **Location**: `benchmark.py:75` (`lag_rls=False` also disables probing) and `:83` (FULL = true SOC + SOH).
- **Fix**:
  - `DARO GT-SOH` (`lag_soh='truth'`) uses the BMS SOC and the true SOH, which isolates the SOH estimator.
  - `DARO w/o probe` already existed. The "w/o RLS" label is changed to "w/o RLS and probing".
  - Test `test_gt_soh_reads_truth`.
- **Validation**:

  | Variant | Δ(−R) |
  |---|---|
  | GT-SOH vs DARO | −0.001 [−0.002, −0.000] |
  | full info vs DARO | −0.001 |

  The value of the true SOC is about 0. Almost all of the "full info" gap is the SOH, and that gap is small.
- **Status**: Fixed.

## P0-D3: Degradation components not ablated separately

- **Fix**: `deg_prices=False` (μ ≡ 0, planner term kept) and `deg_plan=False` (planner term 0, μ kept). Tests `test_wo_deg_prices` and `test_wo_deg_planner`.
- **Validation**:

  | Variant | Δ(−R) | ΔSOH |
  |---|---|---|
  | w/o deg prices | +0.001 [+0.000, +0.002] | 30.70 ppm |
  | w/o deg planner | +0.001 [+0.000, +0.001] | 30.67 ppm |
  | DARO | – | 30.66 ppm |
  | Lag-RLS (both off) | – | 30.86 ppm |

  The two components substitute for each other, and each alone is responsible for almost the whole (small) effect.
- **Status**: Fixed.

## P0-E1: Reserve is a soft constraint

- **Evidence** (main log, 1590 missions):
  - DARO violates the reserve in 4.3 % of missions, mostly in `tight`, where 25.4 % violate. Even the hindsight Oracle violates 25.0 % there, because some k = 0.9 missions are infeasible at the reserve by construction.
  - The mean shortfall of the violating missions is 0.90 SOC-%.
  - Completion is 100 %, with 0 cutoff failures.
- **Fix**: report the violation rate, shortfall, success rate and failure reasons separately (`report_main.md`). Use the text wording "reserve = soft target with penalty w_R; cutoff = predicted constraint". In the theory: no guarantee.
- **Status**: Fixed (reporting) / Open-limitation (no guarantee).

## P0-E2: Infeasibility not visible

- **Fix**: `diag` is logged per mission.
- **Validation**: budget mode is entered in 0.1 % of DARO missions. With a +2 % SOC0 bias the k = 0.9 tight missions become infeasible for **every** method, and all of them run in budget mode (QoS violation up to 99.4 %). See `EXPERIMENT_REPORT.md` RQ3.
- **Status**: Fixed.

## P0-F1: iid bootstrap on clustered data

- **Location**: legacy `figures/exp_results.ipynb` (iid bootstrap over the 1590 missions).
- **Fix**: `evaluation/tase_report.py`: scenario-cluster bootstrap, stratified by family. The iid CI is kept for comparison.
- **Validation** (DARO vs BA-EPD):

  | CI type | Δ(−R) |
  |---|---|
  | iid | +0.490 [+0.395, +0.595] |
  | cluster | +0.490 [+0.235, +0.834] |

  Every claim must use the cluster CI.
- **Status**: Fixed.

## P0-F2: Family weighting

- **Root cause**: combined is 90 of 159 scenarios.
- **Validation**: family-weighted (each family 1/5) gives the following.

  | DARO vs | Scenario-weighted Δ(−R) | Family-weighted Δ(−R) |
  |---|---|---|
  | Lag-RLS | +0.006 [+0.004, +0.008] | +0.001 [−0.002, +0.003] (n.s.) |
  | BA-EPD | | +0.222 |
  | BA-EPD+SOH | | +0.081 |
  | QoS-EPD | | +0.097 |

- **Status**: Fixed (both are reported).

## P0-F3: Time over failed missions

- **Fix**: report time conditional on completion, plus paired time on commonly completed and commonly successful missions.

  | DARO vs | Paired time difference | Missions |
  |---|---|---|
  | Lag-RLS | DARO slower by 0.67 [0.56, 0.79] min | both completed, n = 1590 |
  | BA-EPD+SOH | DARO slower by 1.29 min | |
  | QoS-EPD | DARO faster by 1.94 min | |

- **Status**: Fixed.

## P0-G1: OCV is a digitized loaded curve

- **Location**: `battery_model/real_battery_discharge/`; `VOC_LOAD_DROP_V = 0`; the SOH = 0.85 OCV shape (a "demonstration mapping") clipped below SOH 0.85.
- **Consequence**:
  - The SOC/SOH estimator and the plant share an OCV that is not a measured open-circuit curve.
  - Identifiability results can be optimistic or pessimistic, and the direction is unknown.
- **Mitigation**: the SOH-estimator stress test (P0-G4) with R0 ×1.3 and OCV ±20 mV mismatch.
- **Status**: **Blocked** (needs a GITT/low-rate OCV measurement of the pack at several SOH) / Fixed (text: disclose).

## P0-G2: Lifetime gain is evaluated with the controller's own aging model

- **Evidence**:
  - Recomputing ΔSOH under 7 aging models (Xu, Wöhler b = 1 / 1.5 / 2, σ-stress 0 / ×2, full recharge) gives the same ranking under every model: QoS-EPD < DARO < Lag-RLS < BA-EPD+SOH < BA-EPD < SOH-Grid.
  - DARO vs Lag-RLS: −0.42 % to −1.55 % (the CI excludes 0 under every model).
  - DARO vs QoS-EPD: +0.39 % to +1.23 %, i.e. DARO degrades more.
  - Source: `logs/tase_p0_fixed/degradation_sensitivity.md`.
- **Interpretation**: the sign of the effect is robust to the model, but its size is small (< 2 %) and model-predicted only.
- **Fix**: text. "Model-predicted capacity loss". Remove the lifetime-extension headline numbers unless a model-uncertainty range is attached.
- **Status**: Fixed (analysis) / Open-limitation (no aging experiment).

## P0-G3: Aging fit validity

- **Evidence**:
  - The k_cyc fit uses cells 1 and 2, whose fade differs 4.4×.
  - On the held-out cell 3: RMSE 6.7 pp, R² = 0.46.
  - The fitted constant is 12.03 in the code, which is 7.08·10⁻⁴ normalized.
- **Fix**: text (report the validation error in the parameter table caption).
- **Status**: Fixed (text) / **Blocked** (more cells or cycling data at the mission's DoD and C-rate).

## P0-G4: SOH-estimator validity

- **Evidence** (`logs/tase_p0_fixed/soh_estimator/report.md`, 4 seeds per cell; error = estimate − truth):
  - At low SOC0 with exact SOC0: error ≤ 0.01 at SOH ≥ 0.7, 4/4 runs converge.
  - At full charge (SOC0 = 1), true SOH 0.8: 1/4 runs converge, error down to −0.10. The OCV is flat at high SOC.
  - BMS SOC0 error −2 % at low SOC0: **+0.085 overestimate**. This is the unsafe direction: E_av is overestimated.
  - BMS SOC0 error +2 %: −0.088 underestimate (conservative).
  - R0 ×1.3 with OCV −20 mV at full charge: −0.11 to −0.20 underestimate.
  - True SOH 0.65 lies below the grid floor of 0.7, giving a +0.05 bias.
- **Closed-loop consequence**:
  - With a ±2 % SOC0 error in the full benchmark, DARO stays at 100 % completion.
  - Its reserve violations go from 4.3 % to 4.1 %, and family-weighted −R goes from 0.404 to 0.409.
  - The SOC0 error affects GT-SOH as much as DARO, because the SOC error dominates (`report_soc0err.md`).
  - Results for the aged / full-charge family: `EXPERIMENT_REPORT.md` RQ3.
- **Status**: Fixed (analysis); the estimator itself was not changed.

## P0-G5: Conservative SOH estimate degrades QoS on aged, fully charged, long missions

- **Severity**: critical for the SOH-awareness claim.
- **Location**:
  - The SOH estimator, its grid floor of 0.7 and the flat OCV at high SOC.
  - The planner's infeasibility test and budget fallback in `methods/lag_rls.py:322`.
- **Evidence** (`logs/tase_p0_fixed/report_aged_full.md`; new family `aged_full`; SOC0 = 1, k = 1, 31–46 km, 5 seeds, specified before the run):
  - DARO −R = 0.567.
  - DARO w/o SOH est: 0.314, Δ = −0.254 [−0.461, −0.089].
  - GT-SOH: 0.342.
  - QoS-EPD: 0.306, Δ = −0.261 [−0.493, −0.043].
  - DARO enters budget mode in 55.6 % of missions; mean QoS violation is 9.45 %.
  - Trace `soh0.80_c2_k1` #0: the estimate drops to 0.70 after about 15 min and returns to 0.80 only after about 2.7 h, with 403 budget plans. GT-SOH: 0 budget plans, QoS 0 %.
  - A second effect at SOH 1.0 c2 is independent of the SOH estimate (GT-SOH has the identical trace): with zero energy margin, a late speed-up is followed by budget mode.
- **Root cause**:
  - At full charge the OCV is flat, so the voltage-based SOH estimate is weakly identifiable and biased low under cell-to-cell R0 and OCV variation (the open-loop test shows the same, P0-G4).
  - An underestimated SOH lowers E_av and triggers the "completion first" fallback.
- **Solution (proposed, not implemented)**:
  - Hold the SOH at its prior or last confident value until an identifiability index (OCV slope × SOC excursion) exceeds a threshold, and propagate the estimate's variance into ε.
  - Add a minimum-margin / hysteresis rule before budget mode.
  - It must be validated on a disjoint suite. Tuning it on `aged_full` would be test-set tuning.
- **Validation**: n/a.
- **Limitations**: the main suite does not contain this regime. Its aged scenarios start at low SOC, where the OCV is steep. This is why the problem was not visible in the paper.
- **Status**: Open. The manuscript must report this as a limitation, or the fix must be implemented and validated before submission.

## P0-H1: Same-information alternative

- **Fix**: `methods/budget_grid.py` (`SOH-Grid`).
  - Same estimators as DARO: SOC/SOH, RLS, probing, η, change detection, and the expected-QoS DVFS rule.
  - Decision rule: drive the maximum speed that is predicted to keep the reserve, then the cutoff floor, then budget mode.
  - It was specified before the run and not tuned.
- **Validation**:

  | Method | Completion | Reserve violations | Time on completed missions | Δ(−R) vs DARO |
  |---|---|---|---|---|
  | SOH-Grid | 85.8 % (225 battery-limit failures) | 45.6 % | 4.9 min faster | +2.6 |

- **Diagnosis**: in a traced mission, SOH-Grid drives 5 m/s while the SOH estimate is still at its prior of 1.0. When the estimate converges (about 0.8), the reserve is already spent. DARO's energy price λ > 0 makes it start at 3.5 m/s, which gives an implicit margin against estimator transients.
- **Interpretation**: riding the predicted boundary with estimated states is fragile. SOH-Grid is a minimum-time baseline, not a cost-matched one. The critical same-information, same-objective comparator is **Lag-RLS** (DARO with w_D = 0), and against it DARO's advantage in −R is not significant under family weighting.
- **Status**: Fixed.

## P0-H2: GT-SOH reference

- See P0-D2. GT-SOH is better than DARO by only 0.001 in −R. In the tight family the gain over "w/o SOH est" is 0.505 → 0.480, and the estimator recovers about 86 % of the GT-SOH gain there.
- **Status**: Fixed.

## Non-P0 (P1) items found during the audit

- `paper/method.tex:10` `\input{paper/method_estimation}`: the file is not in the repository. The master file and preamble are not in the repository either.
- Figure paths in the tex are `figures/X.pdf`; the files are in `figures/pdf/`.
- The distances in `motivation.tex` partly do not match `figures/data/motivation_1_distance.pkl`: 9.8 / 7.6 km and the speed ranges do not match.
- Older log directories use the retired 168-scenario suite and must not be cited.
- Recharge is modelled back to SOC0 with CC only; there is no CV phase.
