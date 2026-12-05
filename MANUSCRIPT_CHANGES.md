# Manuscript changes (T-ASE revision)

> **Status (2026-12-05):** implemented in `paper/` in T-ASE format.
> - Master file: `paper/main.tex` (IEEEtran journal, Note to Practitioners, Index Terms).
> - New sections: `introduction.tex` and `conclusion.tex`.
> - Bibliography: `references.bib`.
> - New figures: `figures/tase_figures.py` (`*_tase.pdf`).
> - Cluster-CI numbers: `logs/tase_p0_fixed/paper_numbers.md`.
> - **Author decision: SOH-Grid is not included in the manuscript for now.** The code (`methods/budget_grid.py`) and its results remain in the repository, and the paragraphs below that mention SOH-Grid were not implemented.
> - Open items: references marked `\citeneeded{...}` in red, four incomplete bib entries, authors and affiliation, and the page count (18 pages in the Latin Modern compile check; Times not installed locally).

Every change below is backed by a P0 issue (`P0_ISSUES.md`) and by numbers from `logs/tase_p0_fixed/`.
The repository contains only `paper/motivation.tex`, `paper/method.tex` and `paper/experiments.tex`. The title, abstract, introduction, conclusion and Note to Practitioners are therefore given as drafted replacement text.

Principles applied:

1. Report what was run: simulation only.
2. No optimality or guarantee claims.
3. Report cluster CIs and family-weighted means.
4. Lifetime is model-predicted.
5. The ablation labels say exactly what each variant removes.

---

## 1. Title

Current working title: DARO, a degradation-aware runtime optimiser.

Proposed: **"Degradation- and Aging-Aware Joint Speed and DVFS Control for Battery-Powered Mobile Robots: A Lagrangian-Price Approach Evaluated in Simulation"**

A shorter version without "in simulation" is acceptable only if the abstract says so in its first two sentences.

## 2. Abstract (drafted)

> Battery-powered mobile robots must finish missions whose energy demand depends on driving speed,
> on-board computation and an aging battery whose capacity is only estimated. We present DARO, a
> controller that jointly selects the driving speed and the CPU frequency of the perception computer.
> A real-time loop minimizes a cost per meter (time, energy, expected QoS penalty) at a given energy
> price; a planner re-selects this price every 10 s from on-line estimates of state of charge (SOC),
> state of health (SOH), a recursive-least-squares power model and a cell-to-load loss factor, and
> optionally adds a model-predicted capacity-loss cost. The design is an approximation motivated by a
> Lagrangian decomposition of the mission problem; it enforces the battery limits only through a
> predicted constraint with margins and a budget fallback, without formal guarantees. In 1590 simulated
> missions (159 scenarios × 10 seeds; battery and computing models fitted to published and digitized
> measurements), DARO completes all missions and lowers the evaluation cost relative to rule-based
> baselines by 0.08–0.22 (family-weighted; 95 % scenario-cluster bootstrap CIs exclude zero), with
> reserve violations in 4.3 % of missions. Its advantage over the same controller without the
> degradation cost is not significant under family weighting; the degradation cost reduces the
> model-predicted capacity loss per mission by 0.4–1.6 % across seven aging models at 0.7 min longer
> missions. On aged, fully charged packs the voltage-based SOH estimate converges slowly and makes the
> controller conservative, so it loses QoS compared with energy-optimal driving. Hardware validation is
> left to future work.

## 3. Motivation / Introduction

- Keep the motivation examples, but re-derive the 9.8 / 7.6 km distances and the speed ranges from `figures/data/motivation_1_distance.pkl` (P1). Only 13.0 / 11.5 / 10.2 km match the cache.
- Remove any phrasing that implies field or hardware experiments.
- Change "DARO guarantees mission completion / respects the battery constraint" to "DARO plans against a predicted battery constraint and falls back to a budget mode when it predicts infeasibility".

## 4. Contributions (drafted replacement)

1. A two-timescale controller for joint speed and DVFS selection. A per-step rule minimizes a cost per meter at an energy price, and a 10 s planner re-selects the price from estimated SOC/SOH, with an explicit, logged infeasibility fallback.
2. An on-line estimation layer (RLS power correction with speed probing, cell-to-load loss factor, complexity change detection, voltage-based SOH estimation), with a sensitivity analysis of when SOH is and is not identifiable (full charge, BMS SOC0 error).
3. An optional degradation cost based on an aging model with linearised prices. Its effect is quantified honestly: small (< 2 % model-predicted capacity loss) and robust in sign across seven aging models.
4. A reproducible benchmark (159 scenarios, common random numbers, scenario-cluster statistics, separated metrics and failure reasons) with single-component ablations, a ground-truth-SOH reference, a same-information minimum-time alternative and a hindsight oracle.

Remove contributions that claim "optimal", "guaranteed" or "extends battery life by X %" without the qualifier "model-predicted".

## 5. Problem formulation (`paper/method.tex:230–281`)

- Eq. (objective): keep it, but add after it:
  > "Because SOC and SOH are only estimated and the workload is stochastic, the controller cannot
  > enforce $\mathrm{SOC}_t \ge \mathrm{SOC}_{\mathrm{cut}}$ exactly; Section III-C enforces a predicted
  > version with margins, and Section V reports the empirical violation rates."
- Decomposition paragraph (`:268–281`): replace "the optimal action at every point minimizes …" with:
  > "Under the idealizations of constant complexity, a deterministic plant and a continuous price,
  > the Hamiltonian decouples along the distance … . DARO uses this structure as an approximation
  > (as in ECMS): the price is chosen from a finite grid, re-planned every 10 s, and the
  > idealizations do not hold in the evaluation. We therefore make no optimality claim."
- Add the evaluation objective (already added in commit 0e48a34): J_eval = J (the return without the progress bonus) vs J_DA. State that w_D was chosen from a sweep {0, 1000, 4000, 16000} on the evaluation suite (P0-C2).

## 6. Method

- `method.tex:410–411`: replace "ε = 5 %" with "ε_f = 1 % against the safe floor SOC_f and ε_r = 5 % in the predicted reserve shortfall" (P0-B2).
- `method.tex:433–437` (budget mode): add
  > "The fallback uses the same η-consistent energy prediction as the constraint; it is entered in
  > 0.1 % of the missions."
  This describes the corrected code. If the authors prefer to keep the legacy behaviour, which is equivalent in 1588 of 1590 missions, the text must instead say "drives energy-optimally at full QoS" (P0-B1).
- After the degradation-price linearisation, add:
  > "If the re-linearized prices make the selected price infeasible, the next feasible price is used
  > (never triggered in the benchmark)."
  (P0-B3)
- `\input{paper/method_estimation}` is missing from the repository. Restore it, and in it state:
  - the SOH grid floor of 0.7;
  - that SOH is poorly identifiable at high SOC (flat OCV);
  - the sensitivity to BMS SOC0 error.

## 7. Experiments

### Setup (`experiments.tex:15–40`)

- Line 23: "fitted to measurements of the on-board NVIDIA Jetson TX2" → "fitted to TX2 power and throughput values digitized from [ref]; no TX2 was in the loop".
- Battery: "The OCV curve is a loaded discharge curve digitized from the manufacturer's data; the curve of the aged cell is a scaled mapping (SOH = 0.85)". Parameter table caption: "Aging model fitted on cells 1–2; held-out cell 3: capacity-fade RMSE 6.7 pp (R² = 0.46)."
- Add the sentence: "All results are obtained in simulation."

### Statistics (`experiments.tex:184–185`)

> "Means are given with 95 % confidence intervals from a scenario-cluster bootstrap stratified by
> family (the 10 seeds of a scenario are resampled together); differences are paired. Because 90 of
> the 159 scenarios belong to *combined*, we report scenario-weighted and family-weighted
> (each family 1/5) means."

### Main results (`experiments.tex:246–262`): replace the CIs and qualify

- "+0.088 [+0.082, +0.094]" → "+0.088 [+0.072, +0.107]". "+0.146 [+0.132, +0.161]" → "+0.146 [+0.108, +0.192]". Add the family-weighted values: +0.097 and +0.081.
- "The improvement over every baseline is significant in every family" → "… in every family with at least 15 scenarios; *switch* has only 3 scenarios" (`logs/tase_p0_fixed/per_family_ci.md`).
- Add a row or paragraph for **Lag-RLS** (DARO with w_D = 0), the closest comparator. The difference is +0.006 [+0.004, +0.008] scenario-weighted and +0.001 [−0.002, +0.003] family-weighted, so it is not significant. DARO is slower by 0.67 min.
- Add **SOH-Grid** with an honest explanation. It is a minimum-time rule with the same estimators: 4.9 min faster, but 45.6 % reserve violations and 14.2 % battery-limit failures, because it rides the predicted boundary while the SOH estimate is still converging. It is not a cost-matched baseline.
- Add the **Oracle** (privileged hindsight reference): DARO is 0.026 [0.023, 0.028] worse than the Oracle.
- Table metrics: add the columns success % (completed, no reserve violation, QoS ≤ 5 %), the mean reserve shortfall of violators, and the failure reasons. Report time conditional on completion.
- Decision time 1.95 ms: footnote that it was measured with 18 parallel worker processes on a desktop CPU. Use the single-process numbers from `logs/tase_p0_fixed/timing.json` instead (RQ6).
- New Fig. `figures/pdf/tase_pareto.pdf` (`figures/tase_pareto.py`): DARO is not dominant. It lies on the time–energy/ΔSOH frontier between Lag-RLS and QoS-EPD and close to the Oracle.

### Weight sensitivity (`:300–318`)

Keep it, and add: "the weights were not tuned on a disjoint validation set".

### Aging (`:360–378`)

- "reduces the capacity loss from 30.86 to 30.66 ppm" → add "(model-predicted, same model as in the controller; under six alternative aging models the reduction is 0.4–1.6 %, Table X)". Table X = `logs/tase_p0_fixed/degradation_sensitivity.md`.
- "extends [distance to end of life] by 1.0 % and 4.0 %" → "model-predicted". Add that QoS-EPD's life is 0.4–1.2 % longer than DARO's under every model.
- Add RQ3 results:
  - the aged / full-charge family (`EXPERIMENT_REPORT.md`);
  - the BMS SOC0 ±2 % run: DARO 100 % completion, reserve violations 4.1 %, family-weighted −R 0.409 vs 0.404.

### New robustness subsection: aged packs at full charge

Report the `aged_full` table from `EXPERIMENT_REPORT.md` RQ3, including the negative result (P0-G5). Reword the SOH-awareness claim to: "on-line SOH estimation helps when the mission starts at low SOC (steep OCV), and is harmful at full charge until the estimate becomes identifiable".

### Ablation (`:380–500`)

Rename and add variants:

| Old label | New label | Δ(−R) cluster CI |
|---|---|---|
| w/o λ (mode switching) | **mode switch (architecture replacement: removes λ, expected-QoS DVFS, η, degradation prices)** | +0.058 [+0.045, +0.075] |
| – | **fixed λ = 0** (only the price removed) | +0.009 [+0.003, +0.016] |
| – | **tier price selection** | +0.009 [+0.003, +0.015] |
| w/o RLS | **w/o RLS and probing** | +0.054 [+0.030, +0.083] |
| – | w/o probing | +0.015 [+0.006, +0.026] |
| w/o degradation cost | w/o degradation cost (Lag-RLS) | +0.006 [+0.004, +0.008] |
| – | w/o degradation prices μ | +0.001 [+0.000, +0.002] |
| – | w/o degradation planner term | +0.001 [+0.000, +0.001] |
| w/o SOH estimation | w/o SOH estimation | +0.004 [−0.000, +0.010] |
| – | **GT-SOH** (privileged) | −0.001 [−0.002, −0.000] |
| full info | full info (true SOC + SOH) | −0.001 [−0.002, −0.000] |
| w/o change detection | (same) | +0.072 [+0.063, +0.081] |
| w/o QoS cost | (same) | +0.025 [+0.019, +0.031] |
| w/o loss factor | (same) | +0.000 [−0.000, +0.001] |
| T_p = 1 / T_p = ∞ | (same) | +0.003 / +0.007 |

Text consequences:

- The sentence "the Lagrangian price contributes +0.059" must become "replacing the whole decision rule by mode switching costs +0.058; the price alone is worth +0.009".
- Change detection and the expected-QoS cost are the largest single contributions.
- The loss factor η has no measurable effect, so either drop it from the contributions or call it a safeguard.

## 8. Discussion / Limitations (new subsection, drafted)

> *Limitations.* (i) All results are from simulation; the TX2 power and throughput and the battery
> OCV are digitized, and no hardware-in-the-loop or field run was performed. (ii) The decision times
> are desktop measurements; embedded timing on the TX2 is pending. (iii) Battery life is predicted by
> the aging model that the controller also uses; its sign is robust across seven aging models but its
> magnitude (< 2 %) is not validated by cycling experiments, and the model's held-out fade error is
> 6.7 pp. (iv) The SOC constraint is enforced only as a predicted constraint; 4.3 % of the missions end
> below the reserve (mostly infeasible-by-construction *tight* missions, where the hindsight oracle
> also violates 25 %). (v) SOH is weakly identifiable at high SOC and biased by BMS SOC errors.
> (vi) The degradation weight and cost weights were selected on the evaluation suite.

## 9. Conclusion (drafted)

> We presented a price-based, two-timescale controller for joint speed and DVFS selection on
> battery-powered robots. In simulation it completes all missions and lowers the evaluation cost
> relative to rule-based baselines with fewer reserve violations; most of the gain comes from on-line
> complexity change detection, the expected-QoS DVFS rule and the price structure, whereas the
> degradation cost has a small, model-predicted effect. Hardware validation, measured OCV and aging
> data, and embedded timing are the next steps.

## 10. Note to Practitioners (drafted)

> Robots that carry their own perception computer spend a noticeable share of their battery on
> computation, and this share depends on how fast they drive. This paper describes a controller that
> sets the driving speed and the processor frequency together, using a single "energy price" that is
> updated every few seconds from the battery's estimated state of charge and health. In our
> simulations it completed every mission and needed fewer emergency reserves than simple rule-based
> strategies; a controller that greedily drives as fast as the predicted battery allows, by contrast,
> ran out of reserve in almost half of the missions because battery-health estimates converge slowly.
> Practitioners should note three caveats: the battery-health estimate is unreliable on a fully charged
> pack and when the battery management system misreports the initial charge by a few percent; the
> predicted lifetime benefit of the degradation-aware option is small (about 1 %); and the method has not
> yet been validated on hardware. The decision computation takes about 1 ms on a desktop CPU and will
> need to be measured on the target computer.

## 11. Checklist before submission

- [ ] grep "hardware-in-the-loop|HIL|real robot|field" in all .tex files: none, or explicitly marked as future work.
- [ ] grep "optimal" in method.tex: only "energy-optimal speed" (a definition), no "optimal control law".
- [ ] grep "guarantee": none.
- [ ] Every CI is a cluster CI, and family-weighted values are reported next to scenario-weighted ones.
- [ ] Every lifetime number says "model-predicted".
- [ ] Ablation labels as in §7.
- [ ] Restore `method_estimation.tex`; fix the figure paths (`figures/pdf/`).
- [ ] Re-derive the motivation distances.
