## Return per family (mean [95% CI]); higher is better

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -0.484 [-0.599, -0.370] | -0.285 [-0.327, -0.247] | -0.497 [-0.663, -0.339] | -0.538 [-0.604, -0.467] | -0.222 [-0.260, -0.187] | -0.468 [-0.517, -0.421] |
| DARO util | -0.487 [-0.602, -0.373] | -0.283 [-0.322, -0.248] | -0.498 [-0.663, -0.340] | -0.540 [-0.607, -0.469] | -0.225 [-0.262, -0.190] | -0.470 [-0.519, -0.424] |

## Paired difference in return vs DA-Lag-RLS (w=16000) (mean [95% CI]); > 0 = better than DA-Lag-RLS (w=16000)

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| DARO util | -0.003 [-0.005, -0.001]* | +0.002 [-0.002, +0.006] | -0.001 [-0.002, +0.001] | -0.002 [-0.003, -0.001]* | -0.003 [-0.004, -0.002]* | -0.002 [-0.003, -0.002]* |

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | 100.0 | 22.35 | 28.38 | 0.08 | 4.4 | 0.168 | 30.66 | 2000 |
| DARO util | 100.0 | 22.34 | 28.40 | 0.08 | 4.4 | 0.168 | 30.68 | 1952 |

## Long term: ageing battery, same mission and charge (degradation family)

| policy | SOH 1.000: R / res% / T[min] | SOH 0.900: R / res% / T[min] | SOH 0.850: R / res% / T[min] | SOH 0.800: R / res% / T[min] | km to EOL (C=1/2/3) |
|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -0.209 / 0 / 23.0 | -0.220 / 0 / 22.8 | -0.232 / 0 / 23.2 | -0.237 / 0 / 23.5 | 36835 / 36024 / 32841 |
| DARO util | -0.211 / 0 / 22.9 | -0.223 / 0 / 22.8 | -0.234 / 0 / 23.2 | -0.237 / 0 / 23.5 | 36806 / 35944 / 32840 |

## Charge-limited missions (tight family): R / reserve viol % by SOH x k

| policy | SOH 1.0 k 0.9 | SOH 1.0 k 1.0 | SOH 1.0 k 1.1 | SOH 1.0 k 1.25 | SOH 0.8 k 0.9 | SOH 0.8 k 1.0 | SOH 0.8 k 1.1 | SOH 0.8 k 1.25 |
|---|---|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -1.067 / 100 | -0.211 / 0 | -0.211 / 0 | -0.208 / 0 | -1.458 / 100 | -0.241 / 0 | -0.236 / 0 | -0.235 / 0 |
| DARO util | -1.073 / 100 | -0.212 / 0 | -0.214 / 0 | -0.210 / 0 | -1.465 / 100 | -0.244 / 0 | -0.238 / 0 | -0.238 / 0 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -0.4677 | 30.660 | -0.6210 | -1.0810 | -2.9206 |
| DARO util | -0.4699 | 30.677 | -0.6232 | -1.0834 | -2.9240 |
