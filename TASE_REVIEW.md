# Critical review: DARO for IEEE T-ASE (internal, pre-submission)

Reviewer stance: a critical T-ASE reviewer looking at both the manuscript (`paper/*.tex`) and the repository. The evidence comes from the re-run in `logs/tase_p0_fixed/` (code commit in `COMMIT`); see `EXPERIMENT_REPORT.md` for the numbers.

## Summary of the submission

DARO jointly selects the driving speed and the CPU frequency of a battery-powered rover:

- A per-step rule minimizes a cost per metre at an energy price λ.
- A 10 s planner selects λ from a 15-point grid, using estimated SOC/SOH, an RLS power model, a loss factor, complexity change detection and, optionally, a degradation cost w_D·ΔSOH.
- The evaluation is 159 simulated scenarios × 10 seeds, against four rule-based baselines.

## Strengths

1. The engineering problem (computation-aware energy management on aging batteries) is relevant to T-ASE.
2. A clean two-timescale design that is cheap to compute (about 1 ms per step on a desktop).
3. The benchmark uses common random numbers, many scenario families and per-episode battery variation. The code reproduces the paper's logs bit-exactly.
4. A large and real gain over the rule-based baselines that survives the corrected statistics:
   - family-weighted Δ(−R) = +0.08 to +0.22, cluster CIs exclude 0;
   - DARO is better in every family with at least 15 scenarios;
   - 100 % completion and the fewest reserve violations among the non-privileged methods.
5. Weight sensitivity (tab:weights) shows the gain is not tied to one weighting.

## Major concerns (all verified; see P0_ISSUES.md)

1. **No physical validation (P0-A1, A3, G1, G3).**
   - Every result is simulation.
   - The TX2 numbers and the OCV curves are digitized. The aged OCV is a demonstration mapping.
   - The aging model's held-out error (6.7 pp, R² = 0.46) is not reported.
   - A T-ASE reviewer will ask for at least HIL timing and one hardware or measured-battery validation. *Blocked in this repository.*
2. **Claims stronger than the method (P0-B4, E1).**
   - The SOC condition is written as a hard constraint and the decomposition as optimal.
   - The implementation is a heuristic approximation with a predicted constraint. 4.3 % of the missions end below the reserve.
   - Must be rewritten as an approximation, with empirical violation rates.
3. **Degradation-awareness contributes little and is evaluated circularly (P0-G2, C2, D3).**
   - The headline "degradation-aware" component reduces the model-predicted capacity loss by 0.6 % (Xu), or 0.4–1.6 % across 7 aging models.
   - Its cost advantage over Lag-RLS is not significant under family weighting.
   - w_D was chosen on the test suite.
   - The title and contributions over-weight this component.
4. **Statistics (P0-F1, F2).**
   - The iid bootstrap underestimates the CIs by 2–3×.
   - The "All" column is dominated by one family.
   - Corrected; the claims survive against the rule-based baselines but not against Lag-RLS.
5. **Ablation mislabelled (P0-D1, D2).**
   - "w/o λ" replaces four components. The price alone is worth +0.009, not +0.059.
   - "w/o RLS" also removes probing; "full info" also gives the true SOC.
   - Corrected with single-component variants.
6. **Baseline strength (P0-H1).**
   - All baselines were rule-based, with no same-information alternative.
   - Added: SOH-Grid, a minimum-time rule with DARO's estimators. It is faster but fragile (45.6 % reserve violations, 14 % failures).
   - The fair comparator is Lag-RLS, and the paper must report it as such.
7. **SOH estimation is not robust where it matters (P0-G4).**
   - At full charge the SOH estimate converges in only 1/4 runs at SOH 0.8.
   - A −2 % BMS SOC0 error gives an 8.5 pp *over*-estimate, which is the unsafe direction.
   - On the main suite the closed loop is nevertheless robust (soc0err run).
   - **But on a new aged / full-charge / long-mission family (P0-G5), the estimate makes DARO significantly worse than the same controller without SOH estimation (Δ = −0.254 [−0.461, −0.089]) and worse than QoS-EPD (−0.261 [−0.493, −0.043]).**
   - Constraint safety holds (100 % completion, 0 % reserve violations), but QoS collapses in budget mode.
   - The paper's SOH-awareness claim does not hold in this regime as written.

## Minor concerns

- Inconsistent decision-time setups (1.95 ms with 18 workers vs 1.05 ms single process). Embedded timing is missing (P0-A2).
- ε = 5 % in the paper vs 1 % in the code (P0-B2).
- Infeasibility fallback inconsistent with the text (P0-B1, fixed; outcome-neutral).
- Missing `method_estimation.tex`, figure paths, and motivation numbers not reproducible from the caches (P1).
- The loss factor η has no measurable effect (Δ = +0.000). Drop it from the contributions.

## Answers to the research questions (short; details in EXPERIMENT_REPORT.md)

| RQ | Answer |
|---|---|
| RQ1: does SOH matter? | Yes for rule-based control: BA-EPD fails 2.3 % of missions without SOH, and with SOH it reaches 100 % completion. For DARO the SOH estimate matters mainly in `tight` (−R 0.505 → 0.480). |
| RQ2: effectiveness | DARO beats every rule-based baseline (cluster CI, family-weighted). It is tied with Lag-RLS under family weighting and 0.026 worse than the hindsight Oracle. |
| RQ3: SOH awareness (1 / est / GT) | Main suite: estimate ≈ GT (Δ = 0.001), and both are better than SOH ≡ 1 (+0.004, concentrated in tight). Aged / full charge: the estimate is **harmful** (DARO 0.567 vs SOH ≡ 1 0.314 vs GT 0.342), because of a slow, low-biased estimate (P0-G5). Under SOC0 error, GT-SOH is not better than the estimate. |
| RQ4: degradation objective | −0.6 % model-predicted ΔSOH vs Lag-RLS at +0.67 min. Robust in sign under 7 models, small in size. QoS-EPD degrades less than DARO. |
| RQ5: Pareto | DARO is not dominant. It lies on the frontier between Lag-RLS and QoS-EPD, close to the Oracle. BA-EPD(+SOH) and SOH-Grid are faster but dominated in reserve, energy and ΔSOH. |
| RQ6: timing | Desktop, single process: mean 1.06 ms, median 0.84, p95 3.40, p99 3.53, max 135 ms (single outlier), 0 misses of the 1 s deadline; the planner call takes 2.6 ms every 10 s. Embedded timing blocked. |

## Recommendation

**CONDITIONAL GO.** Submit to T-ASE only after:

1. The manuscript changes in `MANUSCRIPT_CHANGES.md`:
   - simulation-only framing;
   - approximation / no-guarantee wording;
   - corrected CIs and family weighting;
   - Lag-RLS, SOH-Grid and Oracle reported;
   - relabelled ablation;
   - model-predicted lifetime with the sensitivity table;
   - a limitations section.
2. Either fixing P0-G5 (uncertainty-aware SOH estimate; validated on a disjoint suite) or stating it explicitly as a limitation, with the aged_full result in the paper.
3. Re-positioning the contribution away from "degradation-aware" as the headline, since its effect is < 2 % and not significant in cost, towards computation-aware joint speed/DVFS control under estimated battery state.
4. Ideally, at least one of the blocked items (embedded TX2 timing; a measured OCV; HIL runs). Without any of them, the main risk is a "simulation-only" rejection, which no code change can remove.

As written, the current manuscript is a **NO-GO**: hard-constraint/optimality claims, iid CIs, a mislabelled ablation, and lifetime claims evaluated with the controller's own model.
