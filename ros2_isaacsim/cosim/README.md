# DARO co-simulation: Isaac Sim + EVIS + mechanical/computing/battery plant

One Python process (the Isaac Sim Python) closes the loop

```
Isaac Sim 6 (Leatherback, scene, route follower)  ──frame k──▶  EVIS (pure torch core, GPU)
        ▲ speed limit                                              │ events, timestamped
        │                                                          ▼
  controller (1 Hz) ◀── observation ── plant (1 control period) ◀─ Batcher (40 ms, by timestamp)
   fixed / schedule /     (BMS SOC,     motor model on the actual speed profile
   DARO & baselines        V, I, T,     EventComputeModel(N, v, f) → util, P_comp, throughput
   (POLICIES)              thr, ...)    2RC ECM + SOH + thermal + BMS  (HilRobotEnv)
        │ cpu_frequency (virtual DVFS of the modelled TX2)
        └──────────────────────────────────────────────────────────▶ plant
```

No ROS, network or wall-clock time in the loop. ROS 2 is optional and only publishes
(odometry, EVIS events per batch) for visualisation.

## Files

| File | Role |
|---|---|
| `run_cosim.py` | entry point: YAML config → backend, plant, controller; episode loop; logging |
| `env.py` | `DaroCoSimEnv` (`reset(seed, scenario)`, `step({"speed", "cpu_frequency"})`), `SyntheticBackend` (offline) |
| `isaac_backend.py` | Isaac Sim + EVIS backend: frame stepping, route follower, odometry, batches |
| `plant.py` | `CoSimPlant` (on `pc/daro_hil/hil_env.HilRobotEnv`), `EventComputeModel`, `SensorBus`, `PeriodMeasurement` |
| `clock.py` | `SimClock` (frame-based schedule) and `check_batches` |
| `controllers.py` | `FixedController`, `ScheduleController`, `PolicyController` (any `evaluation.benchmark.POLICIES` entry) |
| `logger.py` | `meta.json`, `control.csv`, `batches.csv`, `frames.csv` |
| `configs/` | examples, EVIS calibration, system tests |
| `analysis/evis_calibration.py` | EVIS speed × complexity × threshold statistics vs Table II |
| `analysis/system_tests.py` | checks of Tests 1–9 on the logs |
| `plant_variants.py` | optional plant-only model variants (`plant_model:`), see `MODEL_INDEPENDENCE_REPORT.md` |
| `data/` | data of the variants (built by `analysis/build_plant_data.py`, provenance inside each file) |
| `analysis/build_plant_data.py` | builds `data/` from the LiPo dataset (held-out cells) and the digitised throughput CSV |
| `analysis/independence_tests.py` | plant–controller independence tests (fixed actions, replay of Isaac+EVIS runs) |
| `analysis/pybamm_feasibility.py` | PyBaMM SPMe feasibility check against the LiPo cells (separate venv) |
| `../tx2/profile_event_replay.py` | offline event-replay profiling on the TX2 (EVIS HDF5 → apps, DVFS sweep, INA3221) |
| `run_system_tests.sh` | runs the Isaac system tests |
| `../tests/test_cosim_offline.py` | offline unit/integration tests (no Isaac) |

Reused without change: `simulator/daro_sim.py` (scene, robot, route follower; imported as a
module), `simulator/evis_camera.py`, `pc/daro_hil/hil_env.py`, `envs/robot_env.py` (all models),
`methods/*` (controllers). Moved: `OdomAccumulator` → `pc/daro_hil/odometry.py` (shared with
`pc/mission_node.py`). Fixed: `pc/daro_hil/events.Batcher` window boundaries.

## Time

| Module | Period | How |
|---|---|---|
| physics, rendering, EVIS | 1/60 s | one `simulation_app.update()` = frame k, t = k/60 (timeline step checked every frame, `frame_dt_err_max`) |
| event batch | 40 ms | events carry timestamps (jittered within the frame interval); windows `t0 + k·0.04` closed when the frame time passes their end; empty windows kept |
| controller | 1 s | every 60 frames; the period's 25 batches are complete when the plant steps (`batch_ok`) |
| planner tick | 10 s | every 10 control steps (`planner_tick`; DARO replans internally every `replan_s` = 10 control steps) |
| battery | 1 s | `ECMBattery.step(P, dt)` with the elapsed simulation time of the period (exact RC transitions) |
| motor power | 1/60 s | `P_motor(v_k, a_k)` evaluated per frame and averaged over the period |

Real-time factor is logged only (`--set simulation.realtime=true` paces to the wall clock;
`simulation.wall_delay_ms` injects random delays for Test 7). Episode start: the rover is
brought to rest (not part of the episode), then the batch grid and odometry restart at that
frame. The rover is not teleported (constrained suspension, see `daro_sim.load_leatherback`).

## Observation and ground truth

- `obs` (to the controller): `RobotEnv._get_obs()` — speed, CPU frequency, **BMS SOC**
  (rated-capacity coulomb counter), SOH = 1.0 (unknown), temperature, terminal voltage,
  remaining distance, current, throughputs, QoS targets, mission length/fraction; with
  `battery.realism: true` voltage/current sensor noise, BMS gain error and per-episode cell
  variation (as in the paper's evaluation).
- `env.sensors` (`SensorBus`): last period's `events_per_batch`, `cpu_util`, `compute_power_w`,
  `motor_power_w`, `speed_mps`, `cpu_ghz`, `throughput`. Access to `.battery` raises unless
  `simulation.privileged_sensors: true` (oracle debugging only; recorded in `meta.json`).
- `info` / `control.csv`: ground truth (true SOC/SOH, RC voltages, OCV, energies, termination).

## Running

```bash
cd ros2_isaacsim
PY=~/miniconda3/envs/env_isaacsim/bin/python          # Isaac Sim 6 Python
$PY cosim/run_cosim.py --config cosim/configs/example_fixed.yaml --out ../logs/cosim/example
$PY cosim/run_cosim.py --config cosim/configs/example_daro.yaml  --out ../logs/cosim/daro
$PY cosim/run_cosim.py --config cosim/configs/example_fixed.yaml --set controller.speed=4 --set environment.complexity=high
# offline (no Isaac Sim / GPU):
$PY cosim/run_cosim.py --config cosim/configs/example_fixed.yaml --set simulation.backend=synthetic

# tests
$PY tests/test_cosim_offline.py
ISAAC_PYTHON=$PY bash cosim/run_system_tests.sh ../logs/cosim/system_tests
$PY cosim/analysis/system_tests.py ../logs/cosim/system_tests
# EVIS calibration (9 runs, see configs/evis_calibration.yaml)
for s in 7 8 9; do for c in low medium high; do
  $PY cosim/run_cosim.py --config cosim/configs/evis_calibration.yaml \
      --set environment.complexity=$c --set environment.scene_seed=$s --out ../logs/cosim/evis_calibration/${c}_s$s
done; done
$PY cosim/analysis/evis_calibration.py ../logs/cosim/evis_calibration
# plant-controller independence (replays the calibration runs; no Isaac Sim needed)
$PY cosim/analysis/build_plant_data.py
$PY cosim/analysis/independence_tests.py
```

The stand-alone simulator (`simulator/launch_daro_sim.sh`, ROS/HIL pipeline) is unchanged and
still works without `--event-camera evis`.

## Configuration

See `configs/example_fixed.yaml` (all keys with defaults in `run_cosim.DEFAULTS`). Episodes:
`episodes: [{soc_init, soh_init, mission_distance_m, max_time_s, plant, controller}, ...]`
override the defaults per episode. Model mismatch: `plant: {motor_base_w, motor_linear_w_per_mps,
motor_cubic_w_per_mps3, compute_scale}` (true plant only; controllers keep the nominal models).
Sensor noise: `battery.realism`. Computing model: `computing.model` (`util` default; this sets
the model of the plant AND of the controllers).

Plant-only model variants (`plant_model:`, also per episode; never passed to a controller):

Defaults of `run_cosim.py` (since the Orin NX / battery revision): `plant_model: {compute_platform:
orin_nx, battery_backend: independent_ecm}`, `battery.nominal: corrected`, `computing.controller_nominal:
orin_nx`. To reproduce the earlier (TX2, legacy OCV) setting: `--set plant_model.compute_platform=tx2
--set plant_model.battery_backend=nominal_ecm --set battery.nominal=legacy --set computing.controller_nominal=tx2`.
`DaroCoSimEnv` used directly keeps the TX2 / legacy defaults.

```yaml
plant_model:
  compute_platform: tx2             # or orin_nx: Orin NX APP-OP lookup table (ORIN_NX_PROFILING_REPORT.md)
  orin_mapping: cpu                 # or gpu: optical flow on the GPU (deployment mapping, not validated)
  app_dt: missing                   # APP-DT code unavailable: q_DT = q_OP, flagged; or tx2_fit
  battery_backend: nominal_ecm      # or independent_ecm: rested OCV + 2RC of cells 3/4 (BATTERY_MODEL_VALIDATION_REPORT.md)
                                    # or lipo_ocv_ecm: pseudo-OCV of cells 3/5 (old variant)
  battery_r_scale: 1.0              # L2 perturbations ...
  battery_capacity_scale: 1.0
  throughput: fit                   # or table: lookup of the digitised throughput data
  compute_power: null               # or util / measured: plant computing power model only
  compute_power_scale: 1.0
  motor_scale: 1.0
  motor_const_w: 0.0                # unmodelled constant load while moving [W]
  motor_turn_w_per_radps: 0.0       # unmodelled turning load [W per rad/s]
```

Validation levels and what each variant does and does not show: `MODEL_INDEPENDENCE_REPORT.md`;
Orin NX profiling: `ORIN_NX_PROFILING_REPORT.md`; battery OCV correction and SOH re-validation:
`BATTERY_MODEL_VALIDATION_REPORT.md`; open issues: `KNOWN_ISSUES.md`.

## Outputs

`meta.json` (configuration, clock, versions incl. git commit/dirty state, Isaac Sim, EVIS commit,
GPU; per episode: termination, simulated and wall time, RTF, energies, batch completeness),
`control.csv` (per control period: action, observation `obs_*`, plant state and ground truth, EVIS
per-period aggregates, batch checks), `batches.csv` (per 40 ms batch: counts, ON/OFF, processing
time, speed), `frames.csv` (rover state every `frames_every` frames), `events.h5` (raw events,
`event_camera.save_events_h5: true`).
