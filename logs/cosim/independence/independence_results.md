# Plant-controller independence tests (fixed action sequences)

Elapsed 1679 s. Variants: cosim/plant_variants.py. DVFS schedule (Part A): levels (10, 7, 4, 0) per 10-s block.

## A. Replay of the Isaac Sim + EVIS calibration runs (mean over runs; deltas vs nominal plant)

| variant | runs | d_motor_pct | d_compute_pct | d_thr | qos_viol_pct | d_soc_drop_pct | d_v_mean | max_err_PVI | max_err_soc | T_ok | batches_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nominal (L1) | 9 | 0 | 0 | 0 | 39.2 | 0 | 0 | 0.0e+00 | 6.8e-14 | True | True |
| L2 motor x1.15 | 9 | 15.2 | 0 | 0 | 39.2 | 7.38 | -0.0148 | 1.4e-16 | 3.5e-14 | True | True |
| L2 motor +1.5 W const | 9 | 16.9 | 0 | 0 | 39.2 | 8.18 | -0.0168 | 1.4e-16 | 5.7e-14 | True | True |
| L2 motor turn 2 W/(rad/s) | 9 | 2.6 | 0 | 0 | 39.2 | 1.26 | -0.00255 | 0.0e+00 | 5.6e-14 | True | True |
| L2 R0 x1.5 | 9 | 0 | 0 | 0 | 39.2 | 0.725 | -0.0932 | 1.5e-16 | 6.1e-14 | True | True |
| L2 capacity x0.93 | 9 | 0 | 0 | 0 | 39.2 | 7.53 | 1.05e-05 | 1.5e-16 | 4.4e-14 | True | True |
| L2 compute power x1.10 | 9 | 0 | 10 | 0 | 39.2 | 5.31 | -0.0109 | 0.0e+00 | 4.1e-14 | True | True |
| L3 throughput table | 9 | 0 | 3.77 | 1.51 | 41 | 2.03 | -0.00392 | 1.5e-16 | 6.4e-14 | True | True |
| L3 compute power measured-table | 9 | 0 | -7.42 | 0 | 39.2 | -3.96 | 0.00786 | 1.6e-16 | 4.0e-14 | True | True |
| L3 battery lipo_ocv_ecm | 9 | 0 | 0 | 0 | 39.2 | -7.25 | 1.16 | 1.5e-16 | 7.1e-14 | True | True |
| combined (L3 batt + table + L2 mech/R0) | 9 | 32.2 | 3.77 | 1.51 | 41 | 9.58 | 1.06 | 1.3e-16 | 7.5e-14 | True | True |

## B. Closed loop, synthetic backend (1500 m, SOC0 0.6, SOH 0.9, c = 2)

| policy | variant | T_s | termination | soc_end | soc_bms_end | energy_kj | qos_viol_pct | soh_hat | xu_dsoh | ah_dsoh |
|---|---|---|---|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | nominal (L1) | 401 | completed | 0.565 | 0.569 | 8.54 | 0 | 1.000 | 1.92e-05 | 2.30e-05 |
| DA-Lag-RLS (w=16000) | L2 motor x1.15 | 420 | completed | 0.562 | 0.566 | 9.16 | 0 | 1.000 | 2.00e-05 | 2.47e-05 |
| DA-Lag-RLS (w=16000) | L2 motor +1.5 W const | 388 | completed | 0.562 | 0.566 | 9.26 | 0 | 1.000 | 2.01e-05 | 2.49e-05 |
| DA-Lag-RLS (w=16000) | L2 motor turn 2 W/(rad/s) | 401 | completed | 0.565 | 0.569 | 8.54 | 0 | 1.000 | 1.92e-05 | 2.30e-05 |
| DA-Lag-RLS (w=16000) | L2 R0 x1.5 | 401 | completed | 0.564 | 0.568 | 8.6 | 0 | 1.000 | 1.93e-05 | 2.32e-05 |
| DA-Lag-RLS (w=16000) | L2 capacity x0.93 | 401 | completed | 0.562 | 0.569 | 8.54 | 0 | 1.000 | 2.00e-05 | 2.30e-05 |
| DA-Lag-RLS (w=16000) | L2 compute power x1.10 | 396 | completed | 0.563 | 0.567 | 8.95 | 0 | 1.000 | 1.97e-05 | 2.41e-05 |
| DA-Lag-RLS (w=16000) | L3 throughput table | 401 | completed | 0.565 | 0.569 | 8.54 | 0 | 1.000 | 1.92e-05 | 2.30e-05 |
| DA-Lag-RLS (w=16000) | L3 compute power measured-table | 433 | completed | 0.565 | 0.569 | 8.45 | 0 | 0.900 | 1.91e-05 | 2.28e-05 |
| DA-Lag-RLS (w=16000) | L3 battery lipo_ocv_ecm | 401 | completed | 0.566 | 0.569 | 8.53 | 0 | 1.000 | 1.89e-05 | 2.24e-05 |
| DA-Lag-RLS (w=16000) | combined (L3 batt + table + L2 mech/R0) | 407 | completed | 0.560 | 0.564 | 9.94 | 0 | 1.000 | 2.07e-05 | 2.61e-05 |
| Lag-RLS | nominal (L1) | 390 | completed | 0.564 | 0.568 | 8.61 | 0 | 1.000 | 1.93e-05 | 2.32e-05 |
| Lag-RLS | L2 motor x1.15 | 409 | completed | 0.562 | 0.566 | 9.23 | 0 | 1.000 | 2.01e-05 | 2.49e-05 |
| Lag-RLS | L2 motor +1.5 W const | 385 | completed | 0.562 | 0.566 | 9.27 | 0 | 1.000 | 2.01e-05 | 2.50e-05 |
| Lag-RLS | L2 motor turn 2 W/(rad/s) | 390 | completed | 0.564 | 0.568 | 8.61 | 0 | 1.000 | 1.93e-05 | 2.32e-05 |
| Lag-RLS | L2 R0 x1.5 | 390 | completed | 0.564 | 0.568 | 8.67 | 0 | 1.000 | 1.94e-05 | 2.34e-05 |
| Lag-RLS | L2 capacity x0.93 | 390 | completed | 0.562 | 0.568 | 8.61 | 0 | 1.000 | 2.01e-05 | 2.32e-05 |
| Lag-RLS | L2 compute power x1.10 | 386 | completed | 0.563 | 0.567 | 9.02 | 0 | 1.000 | 1.98e-05 | 2.43e-05 |
| Lag-RLS | L3 throughput table | 390 | completed | 0.564 | 0.568 | 8.61 | 0 | 1.000 | 1.93e-05 | 2.32e-05 |
| Lag-RLS | L3 compute power measured-table | 419 | completed | 0.565 | 0.568 | 8.56 | 0 | 0.900 | 1.92e-05 | 2.31e-05 |
| Lag-RLS | L3 battery lipo_ocv_ecm | 390 | completed | 0.565 | 0.569 | 8.6 | 0 | 1.000 | 1.90e-05 | 2.26e-05 |
| Lag-RLS | combined (L3 batt + table + L2 mech/R0) | 397 | completed | 0.560 | 0.564 | 10 | 0 | 1.000 | 2.08e-05 | 2.63e-05 |
| BA-EPD | nominal (L1) | 388 | completed | 0.565 | 0.569 | 8.53 | 0 | nan | 1.92e-05 | 2.30e-05 |
| BA-EPD | L2 motor x1.15 | 388 | completed | 0.562 | 0.566 | 9.3 | 0 | nan | 2.02e-05 | 2.51e-05 |
| BA-EPD | L2 motor +1.5 W const | 388 | completed | 0.562 | 0.566 | 9.15 | 0 | nan | 2.00e-05 | 2.47e-05 |
| BA-EPD | L2 motor turn 2 W/(rad/s) | 388 | completed | 0.565 | 0.569 | 8.53 | 0 | nan | 1.92e-05 | 2.30e-05 |
| BA-EPD | L2 R0 x1.5 | 388 | completed | 0.564 | 0.568 | 8.59 | 0 | nan | 1.93e-05 | 2.31e-05 |
| BA-EPD | L2 capacity x0.93 | 388 | completed | 0.562 | 0.569 | 8.53 | 0 | nan | 2.00e-05 | 2.30e-05 |
| BA-EPD | L2 compute power x1.10 | 388 | completed | 0.563 | 0.567 | 8.9 | 0 | nan | 1.97e-05 | 2.40e-05 |
| BA-EPD | L3 throughput table | 388 | completed | 0.565 | 0.569 | 8.53 | 0 | nan | 1.92e-05 | 2.30e-05 |
| BA-EPD | L3 compute power measured-table | 388 | completed | 0.564 | 0.568 | 8.73 | 0 | nan | 1.94e-05 | 2.35e-05 |
| BA-EPD | L3 battery lipo_ocv_ecm | 388 | completed | 0.566 | 0.569 | 8.52 | 0 | nan | 1.89e-05 | 2.24e-05 |
| BA-EPD | combined (L3 batt + table + L2 mech/R0) | 388 | completed | 0.560 | 0.564 | 9.96 | 0 | nan | 2.07e-05 | 2.61e-05 |
| fixed:3.0 | nominal (L1) | 502 | completed | 0.563 | 0.567 | 9.07 | 0 | nan | 1.99e-05 | 2.44e-05 |
| fixed:3.0 | L2 motor x1.15 | 502 | completed | 0.560 | 0.564 | 9.68 | 0 | nan | 2.07e-05 | 2.61e-05 |
| fixed:3.0 | L2 motor +1.5 W const | 502 | completed | 0.559 | 0.564 | 9.86 | 0 | nan | 2.09e-05 | 2.66e-05 |
| fixed:3.0 | L2 motor turn 2 W/(rad/s) | 502 | completed | 0.563 | 0.567 | 9.07 | 0 | nan | 1.99e-05 | 2.44e-05 |
| fixed:3.0 | L2 R0 x1.5 | 502 | completed | 0.562 | 0.566 | 9.12 | 0 | nan | 2.00e-05 | 2.46e-05 |
| fixed:3.0 | L2 capacity x0.93 | 502 | completed | 0.560 | 0.567 | 9.07 | 0 | nan | 2.08e-05 | 2.44e-05 |
| fixed:3.0 | L2 compute power x1.10 | 502 | completed | 0.560 | 0.565 | 9.59 | 0 | nan | 2.06e-05 | 2.58e-05 |
| fixed:3.0 | L3 throughput table | 502 | completed | 0.563 | 0.567 | 9.07 | 0 | nan | 1.99e-05 | 2.44e-05 |
| fixed:3.0 | L3 compute power measured-table | 502 | completed | 0.563 | 0.567 | 8.87 | 0 | nan | 1.96e-05 | 2.39e-05 |
| fixed:3.0 | L3 battery lipo_ocv_ecm | 502 | completed | 0.564 | 0.567 | 9.06 | 0 | nan | 1.96e-05 | 2.38e-05 |
| fixed:3.0 | combined (L3 batt + table + L2 mech/R0) | 502 | completed | 0.558 | 0.562 | 10.5 | 0 | nan | 2.14e-05 | 2.76e-05 |

## C. Ground-truth isolation: 60/60 checks pass

| check | ok | detail |
|---|---|---|
| (all pass) | True |  |

## D. Degradation cross-model (fixed speed, 1000 m, SOC0 0.9, SOH 0.9)

| variant | speed | T_s | ah | xu_dsoh | ah_dsoh | ah_lo | ah_hi | ratio |
|---|---|---|---|---|---|---|---|---|
| nominal (L1) | 1 | 1e+03 | 0.227 | 3.26e-05 | 3.28e-05 | 2.39e-05 | 4.66e-05 | 0.992 |
| L3 battery lipo_ocv_ecm | 1 | 1e+03 | 0.211 | 3.12e-05 | 3.06e-05 | 2.23e-05 | 4.35e-05 | 1.02 |
| nominal (L1) | 2 | 502 | 0.133 | 2.37e-05 | 1.93e-05 | 1.41e-05 | 2.74e-05 | 1.23 |
| L3 battery lipo_ocv_ecm | 2 | 502 | 0.124 | 2.28e-05 | 1.80e-05 | 1.31e-05 | 2.55e-05 | 1.27 |
| nominal (L1) | 3 | 336 | 0.112 | 2.14e-05 | 1.62e-05 | 1.18e-05 | 2.30e-05 | 1.32 |
| L3 battery lipo_ocv_ecm | 3 | 336 | 0.104 | 2.05e-05 | 1.50e-05 | 1.09e-05 | 2.13e-05 | 1.36 |
| nominal (L1) | 4 | 253 | 0.112 | 2.14e-05 | 1.62e-05 | 1.18e-05 | 2.30e-05 | 1.32 |
| L3 battery lipo_ocv_ecm | 4 | 253 | 0.104 | 2.05e-05 | 1.51e-05 | 1.10e-05 | 2.14e-05 | 1.36 |
| nominal (L1) | 5 | 204 | 0.126 | 2.29e-05 | 1.82e-05 | 1.33e-05 | 2.59e-05 | 1.25 |
| L3 battery lipo_ocv_ecm | 5 | 204 | 0.117 | 2.19e-05 | 1.69e-05 | 1.23e-05 | 2.40e-05 | 1.29 |

```
{
 "nominal (L1)": {
  "spearman_xu_vs_ah": 0.9999999999999999,
  "argmin_xu": 3.0,
  "argmin_ah": 3.0
 },
 "L3 battery lipo_ocv_ecm": {
  "spearman_xu_vs_ah": 0.9999999999999999,
  "argmin_xu": 3.0,
  "argmin_ah": 3.0
 }
}
```

## E. DA-Lag-RLS SOH estimate vs plant truth (12 km, SOC0 0.6)

| variant | soh_true | capacity_true | T_s | termination | soc_end | soc_bms_end | soh_hat | soh_err | gate_released | err_bound |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal (L1) | 1 | 1 | 3.33e+03 | completed | 0.346 | 0.349 | 0.980 | -0.020 | True | 0.0248 |
| L2 R0 x1.5 | 1 | 1 | 3.32e+03 | completed | 0.345 | 0.347 | 0.950 | -0.050 | True | 0.0247 |
| L2 capacity x0.93 | 1 | 0.93 | 3.32e+03 | completed | 0.327 | 0.349 | 0.970 | +0.040 | True | 0.0248 |
| L3 battery lipo_ocv_ecm | 1 | 1 | 3.32e+03 | completed | 0.351 | 0.354 | 1.000 | +0.000 | True | 0.025 |
| nominal (L1) | 0.9 | 0.9 | 3.34e+03 | completed | 0.316 | 0.347 | 0.900 | +0.000 | True | 0.0247 |
| L2 R0 x1.5 | 0.9 | 0.9 | 3.32e+03 | completed | 0.314 | 0.345 | 0.860 | -0.040 | True | 0.0247 |
| L2 capacity x0.93 | 0.9 | 0.837 | 3.32e+03 | completed | 0.294 | 0.346 | 0.880 | +0.043 | True | 0.0248 |
| L3 battery lipo_ocv_ecm | 0.9 | 0.9 | 3.32e+03 | completed | 0.322 | 0.353 | 1.000 | +0.100 | True | 0.025 |
| nominal (L1) | 0.8 | 0.8 | 3.34e+03 | completed | 0.277 | 0.344 | 0.780 | -0.020 | True | 0.0247 |
| L2 R0 x1.5 | 0.8 | 0.8 | 3.33e+03 | completed | 0.274 | 0.342 | 0.720 | -0.080 | True | 0.0246 |
| L2 capacity x0.93 | 0.8 | 0.744 | 3.33e+03 | completed | 0.252 | 0.343 | 0.740 | -0.004 | True | 0.0247 |
| L3 battery lipo_ocv_ecm | 0.8 | 0.8 | 3.32e+03 | completed | 0.286 | 0.351 | 0.980 | +0.180 | True | 0.025 |
