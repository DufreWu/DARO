## Return per family (mean [95% CI]); higher is better

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| Lag-RLS split power | -0.491 [-0.553, -0.430] | -0.265 [-0.284, -0.246] | -0.500 [-0.589, -0.412] | -0.548 [-0.584, -0.509] | -0.232 [-0.252, -0.212] | -0.476 [-0.501, -0.450] |
| Lag-RLS throughput c | -0.485 [-0.546, -0.424] | -0.265 [-0.283, -0.246] | -0.499 [-0.587, -0.413] | -0.544 [-0.580, -0.505] | -0.228 [-0.249, -0.208] | -0.472 [-0.497, -0.446] |

## Paired difference in return vs BA-EPD+SOH (mean [95% CI]); > 0 = better than BA-EPD+SOH

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| Lag-RLS split power | 100.0 | 21.64 | 28.67 | 0.06 | 6.0 | 0.167 | 30.89 | 1880 |
| Lag-RLS throughput c | 100.0 | 21.68 | 28.64 | 0.06 | 5.8 | 0.167 | 30.86 | 1990 |

## Long term: ageing battery, same mission and charge (degradation family)

| policy | SOH 1.000: R / res% / T[min] | SOH 0.900: R / res% / T[min] | SOH 0.850: R / res% / T[min] | SOH 0.800: R / res% / T[min] | km to EOL (C=1/2/3) |
|---|---|---|---|---|---|
| Lag-RLS split power | -0.213 / 0 / 21.7 | -0.228 / 0 / 21.7 | -0.235 / 0 / 22.0 | -0.276 / 30 / 23.0 | 36411 / 35266 / 32770 |
| Lag-RLS throughput c | -0.211 / 0 / 21.8 | -0.226 / 0 / 21.8 | -0.233 / 0 / 22.1 | -0.268 / 30 / 23.0 | 36478 / 35264 / 32819 |

## Charge-limited missions (tight family): R / reserve viol % by SOH x k

| policy | SOH 1.0 k 0.9 | SOH 1.0 k 1.0 | SOH 1.0 k 1.1 | SOH 1.0 k 1.25 | SOH 0.8 k 0.9 | SOH 0.8 k 1.0 | SOH 0.8 k 1.1 | SOH 0.8 k 1.25 |
|---|---|---|---|---|---|---|---|---|
| Lag-RLS split power | -1.077 / 100 | -0.215 / 0 | -0.217 / 0 | -0.215 / 0 | -1.445 / 100 | -0.277 / 30 | -0.241 / 0 | -0.243 / 0 |
| Lag-RLS throughput c | -1.072 / 100 | -0.211 / 0 | -0.213 / 0 | -0.212 / 0 | -1.426 / 100 | -0.268 / 30 | -0.238 / 0 | -0.239 / 0 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| Lag-RLS split power | -0.4757 | 30.890 | -0.6302 | -1.0935 | -2.9470 |
| Lag-RLS throughput c | -0.4719 | 30.863 | -0.6262 | -1.0891 | -2.9409 |
