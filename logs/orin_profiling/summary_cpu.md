# Orin NX APP-OP profiling summary (cpu mapping, auto-generated)

rows: 2808; points (recording x segment x frequency): 468 (plant 252, controller 108, validation 108)

Repeatability (max-min over repeats / median): q_op 2.25 % (p95), P 2.09 % (p95)
Thermal: CPU temperature max 49.2 C; cpufreq cooling state max 0; min observed frequency / set: 1.000

Controller nominal fit (s8): n=108, q RMSE 0.52 batch/s, P RMSE 0.281 W

## Independent validation (s9)

| model | q MAE / RMSE / bias [batch/s] | P MAE / RMSE / bias [W] | util MAE | QoS misclassified | false feasible (q<25 predicted >=25) | actual infeasible |
|---|---|---|---|---|---|---|
| plant (s7 table) | 0.14 / 0.27 / -0.06 | 0.010 / 0.014 / +0.001 | 0.006 | 1 / 108 | 0 | 36 |
| controller, Orin nominal (s8 fit) | 0.42 / 0.52 / +0.05 | 0.260 / 0.289 / -0.107 | 0.430 | 0 / 108 | 0 | 36 |
| controller, TX2 nominal (old) | 11.26 / 15.07 / -7.63 | 3.023 / 3.470 / +3.023 | 0.355 | 40 / 108 | 13 | 36 |
