#!/usr/bin/env bash
# Isaac Sim system tests of the co-simulation (Tests 1-7, 9; Test 8 is evaluated on all logs).
#   ISAAC_PYTHON=~/miniconda3/envs/env_isaacsim/bin/python bash cosim/run_system_tests.sh [OUT]
# then: $ISAAC_PYTHON cosim/analysis/system_tests.py OUT
set -u
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
PY="${ISAAC_PYTHON:-python}"
OUT="${1:-$HERE/../../logs/cosim/system_tests}"
mkdir -p "$OUT"
run() {   # name config [--set ...]
  local name=$1 cfg=$2; shift 2
  if [[ -f "$OUT/$name/meta.json" ]] && grep -q '"finished"' "$OUT/$name/meta.json"; then
    echo "$name: done (skip)"; return; fi
  mkdir -p "$OUT/$name"
  timeout 1800 "$PY" cosim/run_cosim.py --config "$cfg" --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  echo "$name: exit=$? $(grep 'done:' "$OUT/$name.log" | sed 's/.*done: //' | tr '\n' '|')"
}
ros_env() {  # ROS 2 for the realtime+ROS test (as simulator/launch_daro_sim.sh)
  local d="${ROS_DISTRO:-jazzy}"
  [[ -f /opt/ros/$d/setup.bash ]] || { echo "ROS 2 setup /opt/ros/$d not found" >&2; return 1; }
  set +u; source /opt/ros/$d/setup.bash; set -u
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-20}" RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
  export LD_LIBRARY_PATH="/opt/ros/$d/lib:/opt/ros/$d/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
}
T=cosim/configs/tests
run t1_init_reset   $T/t1_init_reset.yaml
run t2_static       $T/t2_static.yaml
run t3_fixed_speed  $T/t3_fixed_speed.yaml
run t4_speed_step   $T/t4_speed_step.yaml
run t5_freq_step    $T/t5_freq_step.yaml
run t6_soh          $T/t6_soh.yaml
run t7a_headless    $T/t7_timing.yaml
( ros_env && run t7b_realtime_ros $T/t7_timing.yaml --set simulation.realtime=true --set simulation.ros=true )
run t7c_wall_delay  $T/t7_timing.yaml --set simulation.wall_delay_ms=20
run t7d_gui         $T/t7_timing.yaml --set simulation.headless=false
run t7e_headless_repeat $T/t7_timing.yaml
run t9_smoke_daro   $T/t9_smoke_daro.yaml
run t9_smoke_fixed  $T/t9_smoke_fixed.yaml
