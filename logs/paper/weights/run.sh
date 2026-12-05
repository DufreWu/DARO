#!/bin/bash
# Cost-weight sensitivity: each weight x0.5 and x2 (DARO's planner and the evaluation use the same weights).
cd "$(dirname "$0")/../../.."
WE=$(python3 -c "print(3/5.23)")
declare -A SETS=(
  [wT_x0.5]="w_time=0.5" [wT_x2]="w_time=2.0"
  [wE_x0.5]="w_energy=$(python3 -c "print(0.5*$WE)")" [wE_x2]="w_energy=$(python3 -c "print(2*$WE)")"
  [wQ_x0.5]="w_qos=1.5" [wQ_x2]="w_qos=6.0"
  [wR_x0.5]="w_reserve=2.5" [wR_x2]="w_reserve=10.0"
)
for name in wT_x0.5 wT_x2 wE_x0.5 wE_x2 wQ_x0.5 wQ_x2 wR_x0.5 wR_x2; do
  echo "=== $name: ${SETS[$name]}"
  python -m evaluation.benchmark --episodes 10 --workers 18 --out logs/paper/weights/$name \
    --set ${SETS[$name]} \
    --policies AS-MF QoS-EPD BA-EPD BA-EPD+SOH 'DA-Lag-RLS (w=16000)' 2>&1 | grep -v '^|'
done
echo ALL_DONE
