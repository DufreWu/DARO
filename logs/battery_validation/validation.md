# Battery model validation on held-out cell 5 (auto-generated)
Pulses: 109 (SOC0 >= 0.15; 5 aborted pulses flagged by the rested-OCV filter excluded for all models); 1C discharges: 13.

| model | pulse MAE mV | pulse RMSE mV | pulse bias mV | 1C dis. MAE mV | 1C dis. RMSE mV | 1C dis. bias mV | capacity to 3.0 V | energy to 3.0 V | SOC from rested OCV (MAE / bias) |
|---|---|---|---|---|---|---|---|---|---|
| original | 174.1 | 194.8 | -174.1 | 158.9 | 178.2 | -158.9 | -2.5 % | -6.5 % | 0.273 / +0.273 |
| corrected | 30.1 | 35.2 | -30.1 | 20.9 | 28.6 | -15.5 | +0.7 % | +0.1 % | 0.017 / +0.014 |
| independent_plant | 12.0 | 14.2 | -11.6 | 13.2 | 22.0 | +7.2 | +1.4 % | +1.4 % | 0.010 / +0.008 |

OCV curves vs rested points (curve - rested), mV:

| cells | pseudo-OCV mean / RMSE | 1C discharge mean / RMSE | legacy _voc/4 mean / RMSE |
|---|---|---|---|
| corrected (1, 2) | +4.6 / 41.1 | -218.4 / 226.3 | -160.2 / 190.5 |
| plant (3, 4) | +2.5 / 53.3 | -244.4 / 257.2 | -173.8 / 202.0 |
| validation (5,) | -1.3 / 45.2 | -219.4 / 230.3 | -167.1 / 196.2 |
