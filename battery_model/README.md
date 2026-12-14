# Battery model: data, identification, parameter sets

Everything battery-related that the controllers, the simulated robot (plant) and the
evaluation use is identified here from the LiPo dataset, on **disjoint cells**:

| Cells | Used for | Parameter file (`params/`) | Script |
|---|---|---|---|
| 1, 2 | controllers' nominal model: EIS 2RC, Xu ageing scale `k_cyc` | `lipo_fit_parameters.json` | `parameter_fitting.py` |
| 1, 2 | controllers' nominal model: time-domain 2RC (slow branches) | `pulse_rc_fit.json` | `fit_pulse_rc.py` |
| 1, 2 | controllers' nominal model, `corrected`: rested OCV + re-identified 2RC | `battery_nominal_corrected.json` | `rested_ocv.py` |
| 3, 4 | **plant only**, `independent`: rested OCV + 2RC, same procedure | `battery_plant_independent.json` | `rested_ocv.py` |
| 3, 4, 5 | **evaluation only**: charge-throughput capacity fade | `ah_fade_independent.json` | `fit_ah_fade.py` |
| 5 | held out: terminal-voltage validation of all models | `logs/battery_validation/validation.{json,md}` | `rested_ocv.py` |
| 3 | held out from the cells 1-2 fits (their validation metrics) | in the files above | |

`params/rested_ocv_points.csv` lists every rested-OCV point with its filter flags.

## Who uses what

| Component | Battery model | Selected by |
|---|---|---|
| Controllers (`methods/`): planner, charge budget, SOH estimator | nominal: `_voc()` and `ECMParams.default()` | `DARO_BATTERY_NOMINAL` = `legacy` (default) / `corrected` |
| DA-Lag-RLS degradation cost | Xu model of `battery_model.py`, `k_cyc` from cells 1-2 | — |
| Plant (`RobotEnv.battery`) | nominal (default) or the cells 3-4 set | `DARO_BATTERY_PLANT` = `nominal` (default) / `independent` |
| Evaluation `delta_soh_ppm` | Xu model, same as DA-Lag-RLS (model-consistent prediction) | — |
| Evaluation `delta_soh_ah_ppm` | charge-throughput fade, cells 3-5 (independent) | — |

`legacy` is the OCV fit of a loaded discharge curve of another battery, combined with
`pulse_rc_fit.json`; it counts the IR drop twice (174 mV MAE on cell 5, see
`logs/battery_validation/validation.md`). It is kept as the default so that all earlier
results reproduce. `corrected` + `independent` is the configuration in which the plant
shares no fitted parameter and no cell with the controllers:

```bash
DARO_BATTERY_NOMINAL=corrected DARO_BATTERY_PLANT=independent python -m evaluation.benchmark ...
python -m evaluation.battery_independence --episodes 3     # A/B/C/D comparison, below
python -m unittest unit_test.test_battery_independence -v  # separation checks
```

The plant setting changes only `RobotEnv`'s own `ECMBattery` (OCV table and 2RC); every
controller builds its nominal model itself and never reads the plant parameters
(`unit_test/test_battery_independence.py`). The only exception is the explicitly
privileged reference `lag_soh='truth'` ("DARO GT-SOH").

## Validation on held-out cell 5

| Model | pulse MAE | 1C discharge MAE | energy to 3.0 V |
|---|---|---|---|
| legacy (`original`) | 174 mV | 159 mV | −6.5 % |
| corrected (cells 1-2) | 30 mV | 21 mV | +0.1 % |
| independent plant (cells 3-4) | 12 mV | 13 mV | +1.4 % |

## Closed-loop check (`logs/battery_independence/report.md`)

Families tight, degradation, mismatch, switch (69 scenarios × 3 seeds), six methods, four
configurations (controllers' nominal / plant): A legacy/nominal (earlier results), B
corrected/nominal, C corrected/independent, D legacy/independent.

* The ranking by return is the same in all four configurations (DA-Lag-RLS first,
  Lag-RLS second), and DA-Lag-RLS's return advantage over every other method has a 95 %
  CI that excludes zero in every configuration.
* The independent fade evaluator orders the methods as the Xu model does: DA-Lag-RLS
  loses less capacity than AS-MF, BA-EPD, BA-EPD+SOH and Lag-RLS, and more than the
  slower QoS-EPD. Against BA-EPD, BA-EPD+SOH and Lag-RLS the differences are small
  (0.3-0.6 ppm of ~69 ppm per mission).
* Reserve violations above the 8.7 % that the k = 0.9 tight scenarios force: in A, 0 pp
  for DA-Lag-RLS and 1.9 pp for Lag-RLS; in C, 1.4 pp for DA-Lag-RLS and 6.8 pp for
  Lag-RLS. B (corrected model, no plant mismatch) has more than C, so the increase
  comes with the corrected nominal model itself, not with the plant mismatch (cause not
  analysed here).

## Limitations

* All data are ~1 Ah single LiPo cells; the 4S 5 Ah pack is a voltage/capacity scaling
  (`r_scale`), not pack data. No temperature dependence was identified.
* The Xu stress shape is from the literature; only its scale `k_cyc` is fitted
  (`degradation_provenance` in `lipo_fit_parameters.json`).
* The charge-throughput evaluator has no SOC, DoD, temperature or C-rate dependence:
  it confirms orderings, it does not predict absolute fade at the mission profile.
* Scenario SOC0 in the tight families is computed with the controllers' nominal model, so
  under the independent plant the energy margin `k` is nominal, not exact.

## Other files

* `battery_model.py`: stand-alone 2RC ECM (`Battery2RCECM`) and the Xu ageing functions
  (`_xu_fd_halfcycle`, `_xu_calendar_fd`, `_DEFAULT_AGING_PARAMS`) imported by `methods/`
  and `evaluation/`.
* `examples/`: constant-speed mission demos of `Battery2RCECM` (own rough power model).
* `tests/test_stress_factors.py`: Xu stress-factor regression test.
* `LiPo_dataset/`: raw data (cells 1-5: capacity, discharge curves, EIS, pulses; `_fit`:
  per-cycle EIS fits). Not included in this repository: it is the public LiPo aging dataset
  (Galeotti et al., Data in Brief 50, 2023) and is needed only to re-run the identification
  scripts; simulation and controllers read the fitted parameters in `params/`.

## Downloading the LiPo dataset

The dataset ("LiPo Battery LP-503562-IS-3 EIS, Capacity, ECM Data", Mendeley Data,
doi:10.17632/stcppt2r68.1, about 170 MB zipped, 470 MB unzipped) is downloaded into
`battery_model/LiPo_dataset/` from the repository root:

```bash
curl -L -o lipo.zip "https://data.mendeley.com/public-api/zip/stcppt2r68/download/1"
unzip -q lipo.zip -d battery_model
mv "battery_model/LiPo Battery LP-503562-IS-3 EIS, Capacity, ECM Data" battery_model/LiPo_dataset
rm lipo.zip
```

This gives `LiPo_dataset/LiPO_1` … `LiPO_5` (capacity, discharge curves, EIS) and
`LiPO_1_fit` … `LiPO_5_fit` (per-cycle ECM fits), the layout the identification scripts expect.

Re-running the three identification scripts reproduces the files in `params/` to solver
precision (relative difference ~1e-7).
