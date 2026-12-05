## Return per family (mean [95% CI]); higher is better

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|
| Oracle | -0.447 [-0.508, -0.391] | -0.254 [-0.271, -0.237] | -0.461 [-0.550, -0.374] | -0.514 [-0.550, -0.475] | -0.203 [-0.224, -0.183] | -0.441 [-0.467, -0.417] |

## Paired difference in return vs BA-EPD+SOH (mean [95% CI]); > 0 = better than BA-EPD+SOH

| policy | tight | switch | mismatch | combined | degradation | all |
|---|---|---|---|---|---|---|

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| Oracle | 100.0 | 22.22 | 28.25 | 0.04 | 3.9 | 0.169 | 30.56 | nan |

## Long term: ageing battery, same mission and charge (degradation family)

| policy | SOH 1.000: R / res% / T[min] | SOH 0.900: R / res% / T[min] | SOH 0.850: R / res% / T[min] | SOH 0.800: R / res% / T[min] | km to EOL (C=1/2/3) |
|---|---|---|---|---|---|
| Oracle | -0.190 / 0 / 22.8 | -0.203 / 0 / 22.8 | -0.211 / 0 / 23.1 | -0.215 / 0 / 23.2 | 37001 / 36133 / 32806 |

## Charge-limited missions (tight family): R / reserve viol % by SOH x k

| policy | SOH 1.0 k 0.9 | SOH 1.0 k 1.0 | SOH 1.0 k 1.1 | SOH 1.0 k 1.25 | SOH 0.8 k 0.9 | SOH 0.8 k 1.0 | SOH 0.8 k 1.1 | SOH 0.8 k 1.25 |
|---|---|---|---|---|---|---|---|---|
| Oracle | -1.018 / 100 | -0.191 / 0 | -0.193 / 0 | -0.191 / 0 | -1.335 / 100 | -0.217 / 0 | -0.215 / 0 | -0.216 / 0 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| Oracle | -0.4412 | 30.557 | -0.5940 | -1.0523 | -2.8857 |
