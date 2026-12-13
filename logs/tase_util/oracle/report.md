## Return per family (mean [95% CI]); higher is better

| policy | tight | switch | mismatch | combined | degradation | appload | appload_tight | all |
|---|---|---|---|---|---|---|---|---|
| Oracle | -0.450 [-0.515, -0.389] | -0.232 [-0.250, -0.214] | -0.460 [-0.556, -0.372] | -0.514 [-0.551, -0.475] | -0.202 [-0.227, -0.178] | -0.360 [-0.419, -0.300] | -0.396 [-0.460, -0.332] | -0.433 [-0.456, -0.409] |

## Paired difference in return vs BA-EPD+SOH (mean [95% CI]); > 0 = better than BA-EPD+SOH

| policy | tight | switch | mismatch | combined | degradation | appload | appload_tight | all |
|---|---|---|---|---|---|---|---|---|

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| Oracle | 100.0 | 21.33 | 27.83 | 0.14 | 3.3 | 0.213 | 31.66 | nan |

## Long term: ageing battery, same mission and charge (degradation family)

| policy | SOH 1.000: R / res% / T[min] | SOH 0.900: R / res% / T[min] | SOH 0.850: R / res% / T[min] | SOH 0.800: R / res% / T[min] | km to EOL (C=1/2/3) |
|---|---|---|---|---|---|
| Oracle | -0.188 / 0 / 22.6 | -0.202 / 0 / 22.6 | -0.210 / 0 / 22.6 | -0.213 / 0 / 22.6 | 37076 / 35492 / 33033 |

## Charge-limited missions (tight family): R / reserve viol % by SOH x k

| policy | SOH 1.0 k 0.9 | SOH 1.0 k 1.0 | SOH 1.0 k 1.1 | SOH 1.0 k 1.25 | SOH 0.8 k 0.9 | SOH 0.8 k 1.0 | SOH 0.8 k 1.1 | SOH 0.8 k 1.25 |
|---|---|---|---|---|---|---|---|---|
| Oracle | -1.030 / 100 | -0.189 / 0 | -0.191 / 0 | -0.190 / 0 | -1.358 / 100 | -0.215 / 0 | -0.214 / 0 | -0.215 / 0 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| Oracle | -0.4329 | 31.663 | -0.5912 | -1.0662 | -2.9660 |
