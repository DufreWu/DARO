## Return per family (mean [95% CI]); higher is better

| policy | appload | appload_tight | all |
|---|---|---|---|
| DA-Lag-RLS (w=16000) | -1.770 [-1.982, -1.542] | -1.749 [-2.038, -1.441] | -1.760 [-1.947, -1.574] |
| DARO util | -0.303 [-0.373, -0.233] | -0.337 [-0.407, -0.268] | -0.320 [-0.369, -0.269] |
| DARO util-pm | -0.314 [-0.390, -0.240] | -0.348 [-0.423, -0.273] | -0.331 [-0.383, -0.276] |

## Paired difference in return vs DA-Lag-RLS (w=16000) (mean [95% CI]); > 0 = better than DA-Lag-RLS (w=16000)

| policy | appload | appload_tight | all |
|---|---|---|---|
| DARO util | +1.446 [+1.158, +1.718]* | +1.412 [+1.140, +1.671]* | +1.429 [+1.234, +1.621]* |
| DARO util-pm | +1.435 [+1.150, +1.707]* | +1.401 [+1.132, +1.658]* | +1.418 [+1.224, +1.610]* |

## Short-term and long-term metrics (all scenarios)

| policy | done % | time [min] | energy [kJ] | QoS viol % | reserve viol % | final SOC | Xu dSOH [ppm/mission] | decision [us] |
|---|---|---|---|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | 100.0 | 18.14 | 23.38 | 51.94 | 0.0 | 0.500 | 37.32 | 1617 |
| DARO util | 100.0 | 18.84 | 23.63 | 0.14 | 0.0 | 0.499 | 37.60 | 1583 |
| DARO util-pm | 100.0 | 18.86 | 23.71 | 0.10 | 0.0 | 0.499 | 37.68 | 1282 |

## Long-term objective J = return - w * dSOH / (1 - SOH_EOL) (mean over all scenarios)

| policy | return | Xu dSOH [ppm] | J (w=1000) | J (w=4000) | J (w=16000) |
|---|---|---|---|---|---|
| DA-Lag-RLS (w=16000) | -1.7597 | 37.317 | -1.9463 | -2.5060 | -4.7451 |
| DARO util | -0.3204 | 37.604 | -0.5084 | -1.0725 | -3.3287 |
| DARO util-pm | -0.3313 | 37.684 | -0.5197 | -1.0850 | -3.3460 |
