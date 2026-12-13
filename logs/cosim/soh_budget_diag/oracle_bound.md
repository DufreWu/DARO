# Offline oracle feasibility bound (auto-generated)

E_req_min = D * min_v (P_motor + P_compute)/v, cell losses ignored (lower bound). E_avail = true cell energy SOC0 -> 0.05. Independent battery plant (nominal R).

| scenario | SOH | E_avail kJ | E_req_min kJ (APP-OP 6.28 W) | v* m/s | ratio | E_req_min kJ (Arc* 5.81 W) | DARO oracle runs: completed / distance km / final SOC |
|---|---|---|---|---|---|---|---|
| tight | 1.0 | 30.9 | 27.5 | 3.24 | 0.89 | 26.6 | 3/3 / 6.00 / 0.056 |
| tight | 0.9 | 27.8 | 27.5 | 3.24 | 0.99 | 26.6 | 3/3 / 6.00 / 0.046 |
| tight | 0.8 | 24.8 | 27.5 | 3.24 | 1.11 | 26.6 | 3/3 / 6.00 / 0.030 |
| very_tight | 1.0 | 25.7 | 27.5 | 3.24 | 1.07 | 26.6 | - |
| very_tight | 0.9 | 23.1 | 27.5 | 3.24 | 1.19 | 26.6 | 3/3 / 6.00 / 0.025 |
| very_tight | 0.8 | 20.6 | 27.5 | 3.24 | 1.33 | 26.6 | 0/3 / 5.70 / 0.020 |
