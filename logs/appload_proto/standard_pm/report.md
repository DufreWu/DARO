## Return per family (mean [95% CI]); higher is better

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -0.484 [-0.595, -0.372] | -0.285 [-0.326, -0.249] | -0.497 [-0.655, -0.332] | -0.538 [-0.606, -0.470] | -0.222 [-0.259, -0.185] | -0.468 [-0.516, -0.423] |
| DARO util-pm | -0.500 [-0.621, -0.382] | -0.268 [-0.300, -0.236] | -0.496 [-0.654, -0.331] | -0.538 [-0.606, -0.470] | -0.219 [-0.256, -0.182] | -0.469 [-0.517, -0.424] |

## Paired difference in return vs DA-Lag-RLS (w=16000) (mean [95% CI]); > 0 = better than DA-Lag-RLS (w=16000)

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| DARO util-pm | -0.016 [-0.032, -0.003]* | +0.017 [+0.004, +0.030]* | +0.001 [-0.001, +0.004] | -0.000 [-0.002, +0.002] | +0.003 [+0.001, +0.005]* | -0.001 [-0.005, +0.001] |

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | 100.0 | 22.35 | 28.38 | 0.08 | 4.4 | 0.168 | 30.66 | 1899 |
| DARO util-pm | 100.0 | 22.09 | 28.45 | 0.12 | 4.8 | 0.168 | 30.71 | 1902 |

## Long term: ageing battery, same mission and charge (degradation family)

| policy | SOH 1.000: R / res% / T[min] | SOH 0.900: R / res% / T[min] | SOH 0.850: R / res% / T[min] | SOH 0.800: R / res% / T[min] | km to EOL (C=1/2/3) |
|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -0.209 / 0 / 23.0 | -0.220 / 0 / 22.8 | -0.232 / 0 / 23.2 | -0.237 / 0 / 23.5 | 36835 / 36024 / 32841 |
| DARO util-pm | -0.204 / 0 / 22.6 | -0.217 / 0 / 22.5 | -0.229 / 0 / 22.8 | -0.239 / 11 / 23.1 | 36882 / 35688 / 32842 |

## Charge-limited missions (tight family): R / reserve viol % by SOH x k

| policy | SOH 1.0 k 0.9 | SOH 1.0 k 1.0 | SOH 1.0 k 1.1 | SOH 1.0 k 1.25 | SOH 0.8 k 0.9 | SOH 0.8 k 1.0 | SOH 0.8 k 1.1 | SOH 0.8 k 1.25 |
|---|---|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -1.067 / 100 | -0.211 / 0 | -0.211 / 0 | -0.208 / 0 | -1.458 / 100 | -0.241 / 0 | -0.236 / 0 | -0.235 / 0 |
| DARO util-pm | -1.109 / 100 | -0.209 / 0 | -0.207 / 0 | -0.201 / 0 | -1.568 / 100 | -0.239 / 0 | -0.233 / 0 | -0.231 / 0 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -0.4677 | 30.660 | -0.6210 | -1.0810 | -2.9206 |
| DARO util-pm | -0.4692 | 30.712 | -0.6228 | -1.0835 | -2.9262 |
