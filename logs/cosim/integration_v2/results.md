# Integration tests v2 (offline, auto-generated)

50/50 checks passed.

| test | check | ok | detail |
|---|---|---|---|
| T1 | low: q_OP = table(N, f) | PASS | max err 0.0e+00 |
| T1 | low: P = table(N, f) | PASS | max err 0.0e+00 |
| T1 | low: APP-DT flagged missing, QoS on APP-OP | PASS |  |
| T1 | low: 25 batches every period | PASS |  |
| T5 | low: P_load = V I | PASS | 0.0e+00 |
| T5 | low: SOC drop = I dt / Q_act | PASS | 3.9e-14 |
| T5 | low: power = motor + compute | PASS |  |
| T3 | low: Orin frequency follows the request each period | PASS |  |
| T3 | low: throughput increases with f, power non-decreasing (+-0.05 W) | PASS |  |
| T1 | medium: q_OP = table(N, f) | PASS | max err 0.0e+00 |
| T1 | medium: P = table(N, f) | PASS | max err 0.0e+00 |
| T1 | medium: APP-DT flagged missing, QoS on APP-OP | PASS |  |
| T1 | medium: 25 batches every period | PASS |  |
| T5 | medium: P_load = V I | PASS | 0.0e+00 |
| T5 | medium: SOC drop = I dt / Q_act | PASS | 2.2e-14 |
| T5 | medium: power = motor + compute | PASS |  |
| T3 | medium: Orin frequency follows the request each period | PASS |  |
| T3 | medium: throughput increases with f, power non-decreasing (+-0.05 W) | PASS |  |
| T1 | high: q_OP = table(N, f) | PASS | max err 0.0e+00 |
| T1 | high: P = table(N, f) | PASS | max err 0.0e+00 |
| T1 | high: APP-DT flagged missing, QoS on APP-OP | PASS |  |
| T1 | high: 25 batches every period | PASS |  |
| T5 | high: P_load = V I | PASS | 0.0e+00 |
| T5 | high: SOC drop = I dt / Q_act | PASS | 7.7e-14 |
| T5 | high: power = motor + compute | PASS |  |
| T3 | high: Orin frequency follows the request each period | PASS |  |
| T3 | high: throughput increases with f, power non-decreasing (+-0.05 W) | PASS |  |
| T2 | events x2 at 5 m/s: periods beyond measured N flagged | PASS | 10/11 periods, N max measured 117142 |
| T2 | beyond measured N: value held at the last node (no extrapolation) | PASS |  |
| T2 | recorded 5 m/s high workload inside the measured range | PASS | N max 69248 |
| T4 | SOH 1.0: plant battery is the cell-3/4 ECM | PASS | pulse_fit:battery_plant_independent.json |
| T4 | SOH 1.0: rest voltage = cell-3/4 OCV table | PASS | 15.5748 vs 15.5748 |
| T4 | SOH 1.0: SOC drop = coulomb count on Q_act = SOH Q_n | PASS | 0.02521 vs 0.02521 |
| T4 | SOH 1.0: terminal voltage below OCV under load | PASS |  |
| T4 | SOH 1.0: mission completed | PASS | completed |
| T4 | SOH 0.8: plant battery is the cell-3/4 ECM | PASS | pulse_fit:battery_plant_independent.json |
| T4 | SOH 0.8: rest voltage = cell-3/4 OCV table | PASS | 15.5062 vs 15.5062 |
| T4 | SOH 0.8: SOC drop = coulomb count on Q_act = SOH Q_n | PASS | 0.03175 vs 0.03175 |
| T4 | SOH 0.8: terminal voltage below OCV under load | PASS |  |
| T4 | SOH 0.8: mission completed | PASS | completed |
| T6 | controllers.py: no reference to the plant models | PASS |  |
| T6 | lag_rls.py: no reference to the plant models | PASS |  |
| T6 | baselines.py: no reference to the plant models | PASS |  |
| T6 | soh_estimator.py: no reference to the plant models | PASS |  |
| T6 | degradation_aware.py: no reference to the plant models | PASS |  |
| T6 | obs SOH channel constant 1 (BMS mode) | PASS |  |
| T6 | plant_model keys absent from the controller config | PASS |  |
| T6 | controller's battery = corrected nominal (cells 1-2), plant's = cells 3-4 | PASS | pulse_fit:battery_nominal_corrected.json / pulse_fit:battery_plant_independent.json |
| T6 | SensorBus.battery refused | PASS |  |
| T6 | SensorBus exposes the whitelist only | PASS | ['compute_power_w', 'cpu_ghz', 'cpu_util', 'events_per_batch', 'motor_power_w', 'speed_mps', 'throughput'] |

## T7 Isaac Sim closed-loop smoke (run_cosim defaults: orin_nx CPU plant + independent_ecm, corrected nominal, controller nominal orin_nx)

`cosim/run_cosim.py --config cosim/configs/example_daro.yaml --set battery.initial_soc=0.6 --set battery.initial_soh=0.9`
(DA-Lag-RLS w=16000, 300 m, medium scene) -> `t7_daro/`

| check | result |
|---|---|
| mission | completed, 300 m in 87 s sim (wall 169 s, RTF 0.51) |
| batches | 2175, all periods complete (25 per period) |
| plant | compute_platform orin_nx_cpu, APP-DT flagged missing, no period beyond measured N |
| controller frequency | 0.96 GHz in 84 periods, 1.1136 GHz in 3 |
| APP-OP QoS | 1/87 periods below 25 (min 24.37 batch/s): 0.96 GHz lies on the QoS boundary of the Orin table |
| battery | SOC 0.600 -> 0.594 (BMS 0.5946), SOH 0.9, terminal 15.03 V |
| mean compute power | 6.27 W |

Result: PASS (smoke: runs end to end with the new plants; not a performance evaluation).
