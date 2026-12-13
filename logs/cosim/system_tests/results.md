
### Test 1 init/reset

- [PASS] **T1** run finished without exception: episodes=2 error=None close_error=None
- [PASS] **T1** two episodes completed to max_time: ['max_time', 'max_time']
- [PASS] **T1** episode 0 initial state: SOC0=0.9 SOH0=1.0 cell={'r0_scale': 1.1869780242779817, 'ocv_offset_v': -0.0024448624099179077, 'aging_shape': 1.2151587519468294}
- [PASS] **T1** episode 1 initial state: SOC0=0.9 SOH0=1.0 cell={'r0_scale': 1.1261496313504553, 'ocv_offset_v': -0.018248987054440134, 'aging_shape': 0.7120177521245301}
- [PASS] **T1** episode 0 starts from zero time/distance/energy: t=1.0 d=0.359 E=9.84 J speed0=0.359
- [PASS] **T1** episode 1 starts from zero time/distance/energy: t=1.0000000000000036 d=0.359 E=9.95 J speed0=0.359
- [PASS] **T1** same action -> similar trajectories (new seed, new cell, other route section): max |d0-d1| = 0.001 m, max |SOC0-SOC1| = 8.75e-06
- [PASS] **T1** EVIS realigned per episode (all batches complete): 

### Test 2 static

- [PASS] **T2** run finished without exception: episodes=1 error=None close_error=None
- [PASS] **T2** rover at rest: max speed 0.0045 m/s
- [PASS] **T2** motor idle power = motor_base_w (P(v=0)): 1.1677 W (model 1.1625 W)
  static background events/batch: mean 516, median 485, p95 795, max 1425, ON frac 0.509
- [PASS] **T2** static background events small vs moving workload (< 5 % of 12k): mean 516 events/batch
  compute power 7.168 W at 1.4208 GHz, util 0.0060, current 0.5570 A, voltage 14.9637 V
- [PASS] **T2** SOC falls by integral(I dt)/(eta Q_act): SOC 0.9 -> 0.898143 in 60 s, max err 3.3e-16

### Test 3 fixed speed

- [PASS] **T3** run finished without exception: episodes=3 error=None close_error=None
  | v_cmd | v_actual (steady) | events/batch | motor W | model P_cold(v) W | compute W | thr | util | QoS viol | P_total W | I A | dSOC/min |
  |---|---|---|---|---|---|---|---|---|---|---|---|
- [PASS] **T3** v_cmd=1: actual speed tracks command: steady 0.996 m/s (min 0.993, max 0.999)
- [PASS] **T3** v_cmd=1: motor power = fitted model at actual speed (+thermal): 2.415 W vs cold fit 2.405 W
- [PASS] **T3** v_cmd=1: compute power = EventComputeModel(v, f, N): max err 1.8e-15 W
  | 1 | 0.996 | 20,903 | 2.41 | 2.41 | 10.09 | 29.97 | 0.171 | 0.000 | 12.50 | 0.838 | 0.00275 |
- [PASS] **T3** v_cmd=3: actual speed tracks command: steady 2.996 m/s (min 2.993, max 2.998)
- [PASS] **T3** v_cmd=3: motor power = fitted model at actual speed (+thermal): 7.550 W vs cold fit 7.506 W
- [PASS] **T3** v_cmd=3: compute power = EventComputeModel(v, f, N): max err 1.8e-15 W
  | 3 | 2.996 | 50,559 | 7.55 | 7.51 | 12.82 | 29.25 | 0.413 | 0.000 | 20.37 | 1.374 | 0.00447 |
- [PASS] **T3** v_cmd=5: actual speed tracks command: steady 4.995 m/s (min 4.985, max 5.003)
- [PASS] **T3** v_cmd=5: motor power = fitted model at actual speed (+thermal): 20.706 W vs cold fit 20.436 W
- [PASS] **T3** v_cmd=5: compute power = EventComputeModel(v, f, N): max err 1.8e-15 W
  | 5 | 4.995 | 66,097 | 20.71 | 20.44 | 9.48 | 5.77 | 0.117 | 0.769 | 30.18 | 2.040 | 0.00654 |

### Test 4 speed step

- [PASS] **T4** run finished without exception: episodes=1 error=None close_error=None
- [PASS] **T4** step to 1 m/s reached (ramp limit 1.33 s): 1.32 s to within 5 %
- [PASS] **T4** step to 3 m/s reached (ramp limit 2.67 s): 2.52 s to within 5 %
- [PASS] **T4** step to 5 m/s reached (ramp limit 2.67 s): 2.42 s to within 5 %
- [PASS] **T4** step to 1 m/s reached (ramp limit 2.67 s): 2.72 s to within 5 %
  events/batch per control period: 2s:20.4k, 4s:19.3k, 6s:19.9k, 10s:23.1k, 12s:24.1k, 14s:21.0k, 16s:22.2k, 18s:20.4k, 20s:20.1k, 22s:36.3k, 24s:48.1k, 26s:54.5k, 28s:49.6k, 30s:48.4k, 32s:48.7k, 34s:51.9k, 36s:53.1k, 38s:48.0k, 40s:50.8k, 42s:59.9k, 44s:71.4k, 46s:67.0k, 48s:68.7k, 50s:81.0k, 52s:64.1k, 54s:64.1k, 56s:63.5k, 58s:70.1k, 60s:64.0k, 62s:43.7k, 64s:23.9k, 66s:19.9k, 68s:19.1k, 70s:21.6k, 72s:20.5k, 74s:19.8k, 76s:22.3k, 78s:18.5k, 80s:19.0k
  terminal voltage around t=20s: 14.9238, 14.9233, 14.8990, 14.8603, 14.8166, 14.8407
  terminal voltage around t=40s: 14.8348, 14.8323, 14.7820, 14.7124, 14.7122, 14.7404
- [PASS] **T4** voltage drops when power steps up (t=40->42 s): 14.8323 -> 14.7122 V
- [PASS] **T4** voltage recovers after step down (t=60->65 s): 14.7139 -> 14.8995 V
- [PASS] **T4** SOC monotone non-increasing: 
- [PASS] **T4** all control periods 25 complete batches: 2000 batches
- [PASS] **T4** event workload follows speed (1 < 3 < 5 m/s, back down at 1 m/s): 21.5k, 49.7k, 67.4k, 20.1k

### Test 5 CPU frequency step

- [PASS] **T5** run finished without exception: episodes=1 error=None close_error=None
  | f GHz | events/batch | compute W | throughput | util | QoS viol |
  |---|---|---|---|---|---|
  | 2.0352 | 50,059.550 | 12.774 | 29.290 | 0.409 | 0.000 |
  | 0.4992 | 50,022.563 | 9.369 | 20.425 | 1.000 | 0.183 |
  | 1.1136 | 52,695.593 | 11.418 | 23.632 | 0.742 | 0.055 |
  | 1.7280 | 50,349.150 | 12.188 | 27.493 | 0.485 | 0.000 |
  | 2.0352 | 49,584.407 | 12.730 | 29.311 | 0.405 | 0.000 |
- [PASS] **T5** logged power/throughput = model(v, f, N) every period: max err 1.8e-15 W, 3.6e-15 batch/s
- [PASS] **T5** throughput increases with f: 20.43, 23.63, 27.49
- [PASS] **T5** frequency takes effect in the period after the command: f(14 s)=2.0352, f(16 s)=0.4992

### Test 6 battery health

- [PASS] **T6** run finished without exception: episodes=3 error=None close_error=None
  | SOH | SOC drop (60 s) | V mean | I mean | P mean | T end | obs SOH | SOC_bms - SOC |
  |---|---|---|---|---|---|---|---|
  | 1.0 | 0.004280 | 14.8249 | 1.3035 | 19.324 | 25.029 | 1.0 | -1.74e-08 |
  | 0.9 | 0.004780 | 14.7316 | 1.3102 | 19.302 | 25.032 | 1.0 | 4.78e-04 |
  | 0.8 | 0.005405 | 14.6729 | 1.3157 | 19.305 | 25.036 | 1.0 | 1.08e-03 |
- [PASS] **T6** SOC drop ratio = (I_0.8/I_1.0)/0.8 (capacity scaling): 1.2628 vs 1.2618
- [PASS] **T6** aged cell: lower terminal voltage, higher current: 
- [PASS] **T6** controller observation SOH stays 1.0 (BMS, SOH unknown): 
- [PASS] **T6** BMS SOC drifts above true SOC when aged (rated-capacity counter): 1.08e-03

### Test 7 timing independence

- [PASS] **T7** run finished without exception: episodes=1 error=None close_error=None
  | run | rtf | wall s | max|dd| m | max|dv| m/s | max rel dN | max|dSOC| | max|dV| | f equal | batches ok |
  |---|---|---|---|---|---|---|---|---|---|
  | t7a_headless | 0.53 | 75 | 0.0000 | 0.0000 | 0.000 | 0.00e+00 | 0.00e+00 | True | True |
  | t7e_headless_repeat | 0.54 | 75 | 0.0000 | 0.0000 | 0.005 | 7.15e-07 | 8.79e-04 | True | True |
- [PASS] **T7** t7e_headless_repeat: same control schedule (periods, frequencies) in simulation time: 40 periods, rtf 0.54
- [PASS] **T7** t7e_headless_repeat: same physical state within rendering/physics nondeterminism: max |dd| 0.0000 m, |dv| 0.0000, |dSOC| 7.2e-07, rel dN 0.005
  | t7b_realtime_ros | 0.62 | 65 | 0.0000 | 0.0000 | 0.005 | 7.45e-07 | 8.31e-04 | True | True |
- [PASS] **T7** t7b_realtime_ros: same control schedule (periods, frequencies) in simulation time: 40 periods, rtf 0.62
- [PASS] **T7** t7b_realtime_ros: same physical state within rendering/physics nondeterminism: max |dd| 0.0000 m, |dv| 0.0000, |dSOC| 7.4e-07, rel dN 0.005
  | t7c_wall_delay | 0.44 | 90 | 0.0000 | 0.0000 | 0.004 | 9.50e-07 | 7.74e-04 | True | True |
- [PASS] **T7** t7c_wall_delay: same control schedule (periods, frequencies) in simulation time: 40 periods, rtf 0.44
- [PASS] **T7** t7c_wall_delay: same physical state within rendering/physics nondeterminism: max |dd| 0.0000 m, |dv| 0.0000, |dSOC| 9.5e-07, rel dN 0.004
  | t7d_gui | 0.53 | 76 | 0.0000 | 0.0000 | 0.004 | 6.91e-07 | 1.37e-03 | True | True |
- [PASS] **T7** t7d_gui: same control schedule (periods, frequencies) in simulation time: 40 periods, rtf 0.53
- [PASS] **T7** t7d_gui: same physical state within rendering/physics nondeterminism: max |dd| 0.0000 m, |dv| 0.0000, |dSOC| 6.9e-07, rel dN 0.004

### Test 8 energy consistency

- [PASS] **T8** P_load = V_terminal x I_battery (all logged periods): max rel err 5.7e-16 over 1028 periods
- [PASS] **T8** P_load = P_motor + P_compute + P_aux: max err 1.1e-14 W
- [PASS] **T8** cell-side energy = OCV I dt: max err 1.4e-14 J
- [PASS] **T8** SOC drop = I dt / (eta SOH Q_n): max err 1.5e-16

### Test 9 closed-loop smoke

- [PASS] **T9** run finished without exception: episodes=1 error=None close_error=None
- [PASS] **T9** t9_smoke_daro: mission completes: completed T=90 s d=300.0 m SOC 0.600->0.591 rtf 0.50
- [PASS] **T9** t9_smoke_daro: commands applied (speed follows v_cmd): median |v - v_cmd| 0.004 m/s, v_cmd 2.65-4.13, f 0.50-2.04 GHz
- [PASS] **T9** t9_smoke_daro: all batches complete, no ROS dependency: 
  t9_smoke_daro: controller decision time 7.05 ms/step
- [PASS] **T9** run finished without exception: episodes=1 error=None close_error=None
- [PASS] **T9** t9_smoke_fixed: mission completes: completed T=103 s d=300.0 m SOC 0.600->0.591 rtf 0.49
- [PASS] **T9** t9_smoke_fixed: commands applied (speed follows v_cmd): median |v - v_cmd| 0.004 m/s, v_cmd 3.00-3.00, f 2.04-2.04 GHz
- [PASS] **T9** t9_smoke_fixed: all batches complete, no ROS dependency: 

63/63 checks passed