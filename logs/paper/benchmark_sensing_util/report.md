## Return per family (mean [95% CI]); higher is better

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| Lag-RLS split power | -0.499 [-0.567, -0.437] | -0.253 [-0.272, -0.236] | -0.504 [-0.587, -0.410] | -0.555 [-0.591, -0.519] | -0.231 [-0.257, -0.207] | -0.481 [-0.507, -0.455] |
| Lag-RLS throughput c | -0.498 [-0.567, -0.436] | -0.252 [-0.272, -0.235] | -0.503 [-0.586, -0.410] | -0.555 [-0.591, -0.518] | -0.231 [-0.256, -0.206] | -0.481 [-0.506, -0.454] |

## Paired difference in return vs BA-EPD+SOH (mean [95% CI]); > 0 = better than BA-EPD+SOH

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| Lag-RLS split power | 100.0 | 21.00 | 28.87 | 0.07 | 7.1 | 0.167 | 31.06 | 1786 |
| Lag-RLS throughput c | 100.0 | 20.95 | 28.89 | 0.06 | 7.2 | 0.167 | 31.07 | 1945 |

## Long term: ageing battery, same mission and charge (degradation family)

| policy | SOH 1.000: R / res% / T[min] | SOH 0.900: R / res% / T[min] | SOH 0.850: R / res% / T[min] | SOH 0.800: R / res% / T[min] | km to EOL (C=1/2/3) |
|---|---|---|---|---|---|
| Lag-RLS split power | -0.215 / 0 / 21.1 | -0.230 / 0 / 21.1 | -0.238 / 0 / 21.4 | -0.260 / 30 / 22.1 | 36527 / 34990 / 32466 |
| Lag-RLS throughput c | -0.214 / 0 / 21.2 | -0.230 / 0 / 21.2 | -0.237 / 0 / 21.4 | -0.260 / 30 / 22.1 | 36543 / 35004 / 32468 |

## Charge-limited missions (tight family): R / reserve viol % by SOH x k

| policy | SOH 1.0 k 0.9 | SOH 1.0 k 1.0 | SOH 1.0 k 1.1 | SOH 1.0 k 1.25 | SOH 0.8 k 0.9 | SOH 0.8 k 1.0 | SOH 0.8 k 1.1 | SOH 0.8 k 1.25 |
|---|---|---|---|---|---|---|---|---|
| Lag-RLS split power | -1.097 / 100 | -0.213 / 0 | -0.218 / 0 | -0.216 / 0 | -1.498 / 100 | -0.263 / 30 | -0.243 / 0 | -0.244 / 0 |
| Lag-RLS throughput c | -1.096 / 100 | -0.212 / 0 | -0.217 / 0 | -0.215 / 0 | -1.502 / 100 | -0.259 / 30 | -0.242 / 0 | -0.243 / 0 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| Lag-RLS split power | -0.4812 | 31.059 | -0.6365 | -1.1024 | -2.9659 |
| Lag-RLS throughput c | -0.4806 | 31.073 | -0.6360 | -1.1021 | -2.9665 |
