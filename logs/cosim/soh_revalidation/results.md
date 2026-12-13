# SOH estimator re-validation (auto-generated)

DA-Lag-RLS w=16000, synthetic backend, SOC0 0.6, seed 0, cell realism on.

| condition | km | SOH | soh_hat end | error end | gate open at s | MAE after gate | RMSE after gate | conv. time s (|e|<=0.02) | bound end | bound coverage | E_avail error end | termination | SOC true end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 12 | 1.0 | 0.980 | -0.020 | 375 | 0.018 | 0.019 | not conv. | 0.025 | 1.00 | -3.7 % | completed | 0.346 |
| original | 12 | 0.9 | 0.900 | +0.000 | 375 | 0.001 | 0.002 | 375 | 0.025 | 1.00 | -0.3 % | completed | 0.316 |
| original | 12 | 0.8 | 0.780 | -0.020 | 375 | 0.034 | 0.035 | not conv. | 0.025 | 0.69 | -4.4 % | completed | 0.277 |
| corrected | 12 | 1.0 | 1.000 | +0.000 | nan | nan | nan | 1 | 0.051 | nan | +0.1 % | completed | 0.351 |
| corrected | 12 | 0.9 | 1.000 | +0.100 | nan | nan | nan | not conv. | 0.051 | nan | +21.6 % | completed | 0.322 |
| corrected | 12 | 0.8 | 1.000 | +0.200 | nan | nan | nan | not conv. | 0.051 | nan | +53.4 % | completed | 0.286 |
| independent | 12 | 1.0 | 1.000 | +0.000 | nan | nan | nan | 1 | 0.051 | nan | -0.2 % | completed | 0.352 |
| independent | 12 | 0.9 | 1.000 | +0.100 | nan | nan | nan | not conv. | 0.051 | nan | +21.6 % | completed | 0.323 |
| independent | 12 | 0.8 | 1.000 | +0.200 | nan | nan | nan | not conv. | 0.051 | nan | +53.6 % | completed | 0.286 |
| indep_r1.5 | 12 | 1.0 | 1.000 | +0.000 | nan | nan | nan | 1 | 0.051 | nan | -0.2 % | completed | 0.350 |
| indep_r1.5 | 12 | 0.9 | 1.000 | +0.100 | nan | nan | nan | not conv. | 0.051 | nan | +21.6 % | completed | 0.321 |
| indep_r1.5 | 12 | 0.8 | 1.000 | +0.200 | nan | nan | nan | not conv. | 0.051 | nan | +56.4 % | completed | 0.284 |
| corrected | 24 | 0.9 | 0.860 | -0.040 | 3672 | 0.034 | 0.035 | not conv. | 0.031 | 0.50 | -18.2 % | max_time | 0.136 |
| corrected | 24 | 0.8 | 0.780 | -0.020 | 3659 | 0.018 | 0.018 | not conv. | 0.031 | 1.00 | -9.5 % | max_time | 0.074 |
| independent | 24 | 0.9 | 0.900 | +0.000 | 3674 | 0.001 | 0.003 | 3674 | 0.031 | 1.00 | +4.4 % | max_time | 0.137 |
| independent | 24 | 0.8 | 0.820 | +0.020 | 3661 | 0.012 | 0.014 | 3661 | 0.031 | 1.00 | +24.3 % | max_time | 0.075 |
