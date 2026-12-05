# T-ASE corrected report

Inputs: logs/paper/benchmark_events/raw.jsonl  
Reference: DA-Lag-RLS (w=16000)

## Integrity

| policy | records | scenarios | duplicates | missing |
|---|---|---|---|---|
| AS-MF | 1590 | 159 | 0 | 0 |
| QoS-EPD | 1590 | 159 | 0 | 0 |
| BA-EPD | 1590 | 159 | 0 | 0 |
| BA-EPD+SOH | 1590 | 159 | 0 | 0 |
| Lag-RLS | 1590 | 159 | 0 | 0 |
| DA-Lag-RLS (w=16000) | 1590 | 159 | 0 | 0 |
| Oracle | 1590 | 159 | 0 | 0 |

## Outcomes (all missions; time also conditional on completion)

| policy | -R (scen.-w.) | -R (fam.-w.) | J_exec | J_DA | compl. % | success % | time all [min] | time compl. [min] | energy [kJ] | res. viol. % | shortfall of violators [SOC %] | QoS % mean / p95 / max | missions QoS>5 % | dSOH [ppm] | budget-mode missions % | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AS-MF | 2.167 | 1.935 | nan | nan | 97.1 | nan | 31.21 | 31.16 | 31.78 | 43.8 | nan | 0.00 / 0.00 / 0.0 | 0.0 | 33.18 | nan | {'n/a': 1590} |
| QoS-EPD | 0.555 | 0.501 | nan | nan | 100.0 | nan | 24.29 | 24.29 | 28.13 | 5.7 | nan | 1.00 / 3.19 / 12.9 | 0.9 | 30.47 | nan | {'n/a': 1590} |
| BA-EPD | 0.957 | 0.625 | nan | nan | 97.7 | nan | 20.45 | 20.45 | 29.51 | 21.4 | nan | 0.51 / 1.56 / 13.9 | 0.9 | 31.56 | nan | {'n/a': 1590} |
| BA-EPD+SOH | 0.613 | 0.485 | nan | nan | 100.0 | nan | 21.05 | 21.05 | 29.32 | 16.1 | nan | 0.66 / 2.19 / 26.8 | 1.4 | 31.42 | nan | {'n/a': 1590} |
| Lag-RLS | 0.472 | 0.404 | nan | nan | 100.0 | nan | 21.68 | 21.68 | 28.64 | 5.9 | nan | 0.06 / 0.24 / 4.1 | 0.0 | 30.86 | nan | {'n/a': 1590} |
| DA-Lag-RLS (w=16000) | 0.467 | 0.403 | nan | nan | 100.0 | nan | 22.35 | 22.35 | 28.38 | 4.3 | nan | 0.07 / 0.24 / 4.3 | 0.0 | 30.66 | nan | {'n/a': 1590} |
| Oracle | 0.441 | 0.376 | nan | nan | 100.0 | nan | 22.22 | 22.22 | 28.25 | 3.9 | nan | 0.04 / 0.00 / 4.6 | 0.0 | 30.56 | nan | {'n/a': 1590} |

## Paired differences vs DA-Lag-RLS (w=16000) (other - ref; positive cost = ref better)

Primary CI: scenario-cluster bootstrap (stratified by family). fw = family-weighted.

| policy | d(-R) [cluster CI] | d(-R) iid CI | d(-R) fw [cluster CI] | d J_exec | d J_DA | d time, both completed [min] | d time, both successful [min] |
|---|---|---|---|---|---|---|---|
| AS-MF | +1.700 [+1.376, +2.059] | [+1.585, +1.819] | +1.532 [+1.214, +1.920] | - | - | +8.86 [+8.50, +9.20] (n=1544) | - |
| QoS-EPD | +0.088 [+0.072, +0.107] | [+0.082, +0.094] | +0.097 [+0.075, +0.121] | - | - | +1.94 [+1.63, +2.26] (n=1590) | - |
| BA-EPD | +0.490 [+0.235, +0.835] | [+0.395, +0.595] | +0.222 [+0.126, +0.345] | - | - | -1.74 [-2.10, -1.40] (n=1554) | - |
| BA-EPD+SOH | +0.146 [+0.108, +0.192] | [+0.132, +0.162] | +0.081 [+0.058, +0.105] | - | - | -1.29 [-1.66, -0.96] (n=1590) | - |
| Lag-RLS | +0.006 [+0.004, +0.008] | [+0.005, +0.007] | +0.001 [-0.001, +0.003] | - | - | -0.67 [-0.79, -0.56] (n=1590) | - |
| Oracle | -0.025 [-0.028, -0.023] | [-0.026, -0.024] | -0.028 [-0.031, -0.024] | - | - | -0.13 [-0.24, -0.02] (n=1590) | - |

## Cost -R per family (mean over missions)

| policy | tight | switch | mismatch | combined | degradation |
|---|---|---|---|---|---|
| AS-MF | 3.702 | 1.044 | 1.279 | 2.141 | 1.509 |
| QoS-EPD | 0.538 | 0.457 | 0.572 | 0.636 | 0.301 |
| BA-EPD | 0.599 | 0.347 | 0.563 | 1.343 | 0.274 |
| BA-EPD+SOH | 0.502 | 0.347 | 0.563 | 0.771 | 0.241 |
| Lag-RLS | 0.485 | 0.266 | 0.498 | 0.545 | 0.228 |
| DA-Lag-RLS (w=16000) | 0.479 | 0.281 | 0.497 | 0.538 | 0.222 |
| Oracle | 0.447 | 0.254 | 0.461 | 0.514 | 0.203 |

## Reserve violations / success per family [%]

| policy | tight rv / succ | switch rv / succ | mismatch rv / succ | combined rv / succ | degradation rv / succ |
|---|---|---|---|---|---|
| AS-MF | 66.7 / nan | 0.0 / nan | 0.0 / nan | 46.9 / nan | 42.2 / nan |
| QoS-EPD | 25.0 / nan | 0.0 / nan | 0.0 / nan | 3.3 / nan | 0.0 / nan |
| BA-EPD | 33.3 / nan | 0.0 / nan | 0.0 / nan | 25.6 / nan | 11.1 / nan |
| BA-EPD+SOH | 27.5 / nan | 0.0 / nan | 0.0 / nan | 20.0 / nan | 3.7 / nan |
| Lag-RLS | 28.7 / nan | 0.0 / nan | 0.0 / nan | 1.8 / nan | 3.3 / nan |
| DA-Lag-RLS (w=16000) | 25.4 / nan | 0.0 / nan | 0.0 / nan | 0.8 / nan | 0.0 / nan |
| Oracle | 25.0 / nan | 0.0 / nan | 0.0 / nan | 0.2 / nan | 0.0 / nan |
