# DARO: Battery Degradation-Aware Runtime Optimization of Mechanical and Computing Resources for Mobile Robots

DARO is a runtime manager for battery-powered mobile robots. It jointly selects the robot
speed and the CPU frequency so that a mission is completed as fast as the current battery
health permits, while keeping the perception throughput (QoS) and the terminal battery
reserve. It works on two timescales:

* **Mission-level planner (every 10 s):** converts the estimated state of charge (SOC) and
  state of health (SOH) into the energy available above the reserve, and selects an energy
  price from a finite grid.
* **Real-time loop (every 1 s):** selects the speed–frequency configuration that minimizes a
  per-meter cost of time, priced energy, expected QoS penalty, and predicted degradation. It
  uses an online-adapted power model.

The manuscript is under review.


![Fresh vs. aged battery on the real rover](media/battery_compare.gif)

## Repository structure

| Folder | Content |
|---|---|
| `methods/` | Controllers. DARO is `degradation_aware.py` (on top of `lag_rls.py`), with the SOH estimator in `soh_estimator.py`. The baselines AS-MF, QoS-EPD, BA-EPD and BA-EPD+SOH are in `baselines.py`, and the SOH-aware greedy strategy in `soh_greedy.py`. |
| `envs/` | Simulated rover: battery plant and BMS, motor and TX2 computing/throughput models (`robot_env.py`), plus the scenario suite (`scenarios.py`, `test_env.py`). |
| `battery_model/` | 2RC equivalent-circuit model, Xu cycle/calendar aging model, parameter identification scripts, and the fitted parameters (`params/`). |
| `evaluation/` | Benchmark runner, metrics, statistical reports (scenario-cluster bootstrap), and analysis scripts. |
| `simulator/` | Hardware-in-the-loop setup: Isaac Sim, the PC nodes, and the Jetson TX2 agent. See [`simulator/README.md`](simulator/README.md). |
| `unit_test/` | Regression tests and model checks. |
| `media/` | Real-world experiment preview (GIF). |
| `videos/` | Scripts that compose the simulation videos. |
| `docs/` | Project page. |

## Installation

Python ≥ 3.10:

```bash
pip install numpy scipy pandas matplotlib
```

Run all commands from the repository root.

## Usage

### Policy names

The benchmark uses the following internal names:

| Name in the code | Name in the paper |
|---|---|
| `DA-Lag-RLS (w=16000)` | DARO |
| `Lag-RLS` | DARO w/o deg. cost ($w_D=0$) |
| `AS-MF`, `QoS-EPD`, `BA-EPD`, `BA-EPD+SOH` | Conventional baselines |
| `SOH-Greedy`, `SOH-Greedy eps=0.1/0.2/0.3` | SOH-Greedy, $\epsilon_R$ = 5/10/20/30 % |
| `DARO fixed lambda=<x>` | DARO with a fixed energy price |
| `DARO w/o SOH est`, `DARO w/o CD`, `DARO w/o RLS`, `DARO w/o QoS cost` | Component ablations |

### Quick start

This runs one scenario family with one seed per scenario and takes a few seconds:

```bash
python -m evaluation.benchmark --episodes 1 --families switch \
  --policies 'DA-Lag-RLS (w=16000)' BA-EPD+SOH 'SOH-Greedy eps=0.3' \
  --ref 'DA-Lag-RLS (w=16000)' --out logs/quickstart
```

It writes the per-mission records (`raw.jsonl`) and a summary (`report.md`) to `--out`.

### Full simulation study

The study covers 159 scenarios in five families with 10 common seeds. It also runs the
application-load families, which are reported in the supplementary material.

```bash
FAM="tight switch mismatch combined degradation appload appload_tight"
B="python -m evaluation.benchmark --episodes 10 --workers 16"

# main comparison
$B --out logs/tase_g5fix/main --families $FAM --ref 'DA-Lag-RLS (w=16000)' \
   --policies AS-MF QoS-EPD BA-EPD BA-EPD+SOH Lag-RLS 'DA-Lag-RLS (w=16000)'

# component ablations
$B --out logs/tase_g5fix/ablation --families $FAM --ref 'DA-Lag-RLS (w=16000)' \
   --policies 'DA-Lag-RLS (w=16000)' 'DARO w/o SOH est' 'DARO w/o CD' 'DARO w/o RLS' \
   'DARO w/o QoS cost' 'DARO fixed lambda=0'

# alternative decision strategies: SOH-Greedy margins and fixed energy prices
$B --out logs/tase_rev_p0/main --families $FAM --ref 'DA-Lag-RLS (w=16000)' \
   --policies 'SOH-Greedy' 'SOH-Greedy eps=0.1' 'SOH-Greedy eps=0.2' 'SOH-Greedy eps=0.3' \
   'DARO fixed lambda=0.1' 'DARO fixed lambda=0.35' 'DARO fixed lambda=1' \
   'DARO fixed lambda=3' 'DARO fixed lambda=10'
```

The full suite takes several hours on 16 cores. To vary a parameter for one run, use
`--set KEY=VAL`. For example, `--set w_time=2.0` changes a weight and
`--set bms_soc0_err=0.02` adds an initial-SOC error.

### Model calibration

* **TX2 computing and throughput models:** `python -m evaluation.check_tx2_fits` refits the
  utilization-based power model and checks the throughput fit. The fit uses data digitized
  from published measurements, stored in `envs/data/`.
* **Battery model:** the simulator and the controllers read only `battery_model/params/`.

## Downloading the LiPo dataset

The dataset ("LiPo Battery LP-503562-IS-3 EIS, Capacity, ECM Data", Mendeley Data,
doi:10.17632/stcppt2r68.1, about 170 MB zipped, 470 MB unzipped) is downloaded into
`battery_model/LiPo_dataset/` from the repository root:

```bash
curl -L -o lipo.zip "https://data.mendeley.com/public-api/zip/stcppt2r68/download/1"
unzip -q lipo.zip -d battery_model
mv "battery_model/LiPo Battery LP-503562-IS-3 EIS, Capacity, ECM Data" battery_model/LiPo_dataset
rm lipo.zip
```

### Tests

```bash
python unit_test/test_soh_gate.py
python unit_test/test_soh_greedy.py
python unit_test/test_util_model.py
python unit_test/test_battery_independence.py
python battery_model/tests/test_stress_factors.py
```

## Acknowledgement

* The battery model is identified on the LiPo aging dataset of Galeotti et al.,
  *Data in Brief*, vol. 50, 2023.
* The rover motor model and the Jetson TX2 throughput, event-rate and power measurements
  follow Shahsavari et al., "A coordinated approach to control mechanical and computing
  resources in mobile robots," *IEEE Transactions on Robotics*, vol. 41, 2025.
* The aging stress factors follow Xu et al., "Modeling of lithium-ion battery degradation
  for cell life assessment," *IEEE Transactions on Smart Grid*, vol. 9, no. 2, 2018.
