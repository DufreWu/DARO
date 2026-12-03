## Return per family (mean [95% CI]); higher is better

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| Lag-RLS split power | -0.468 [-0.540, -0.401] | -0.205 [-0.222, -0.187] | -0.447 [-0.540, -0.362] | -0.503 [-0.539, -0.466] | -0.184 [-0.203, -0.166] | -0.432 [-0.457, -0.408] |
| Lag-RLS throughput c | -0.466 [-0.539, -0.400] | -0.201 [-0.218, -0.184] | -0.446 [-0.538, -0.361] | -0.502 [-0.538, -0.465] | -0.183 [-0.203, -0.164] | -0.431 [-0.456, -0.407] |

## Paired difference in return vs BA-EPD+SOH (mean [95% CI]); > 0 = better than BA-EPD+SOH

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| Lag-RLS split power | 100.0 | 20.91 | 29.30 | 0.07 | 7.9 | 0.166 | 31.41 | 1592 |
| Lag-RLS throughput c | 100.0 | 20.85 | 29.32 | 0.07 | 8.4 | 0.166 | 31.43 | 1723 |

## Long term: ageing battery, same mission and charge (degradation family)

| policy | SOH 1.000: R / res% / T[min] | SOH 0.900: R / res% / T[min] | SOH 0.850: R / res% / T[min] | SOH 0.800: R / res% / T[min] | km to EOL (C=1/2/3) |
|---|---|---|---|---|---|
| Lag-RLS split power | -0.167 / 0 / 21.1 | -0.183 / 0 / 21.1 | -0.190 / 0 / 21.3 | -0.214 / 37 / 21.9 | 35643 / 34523 / 32477 |
| Lag-RLS throughput c | -0.167 / 0 / 21.1 | -0.182 / 0 / 21.1 | -0.189 / 0 / 21.3 | -0.212 / 40 / 22.0 | 35654 / 34535 / 32479 |

## Charge-limited missions (tight family): R / reserve viol % by SOH x k

| policy | SOH 1.0 k 0.9 | SOH 1.0 k 1.0 | SOH 1.0 k 1.1 | SOH 1.0 k 1.25 | SOH 0.8 k 0.9 | SOH 0.8 k 1.0 | SOH 0.8 k 1.1 | SOH 0.8 k 1.25 |
|---|---|---|---|---|---|---|---|---|
| Lag-RLS split power | -1.111 / 100 | -0.164 / 0 | -0.170 / 0 | -0.168 / 0 | -1.527 / 100 | -0.212 / 33 | -0.195 / 0 | -0.197 / 0 |
| Lag-RLS throughput c | -1.105 / 100 | -0.165 / 0 | -0.170 / 0 | -0.167 / 0 | -1.525 / 100 | -0.209 / 33 | -0.194 / 0 | -0.196 / 0 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| Lag-RLS split power | -0.4324 | 31.414 | -0.5895 | -1.0607 | -2.9456 |
| Lag-RLS throughput c | -0.4314 | 31.429 | -0.5886 | -1.0600 | -2.9458 |
