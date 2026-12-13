#!/bin/bash
# Full re-run after the P0-G5 fix (commit in COMMIT): stage A (main + oracle), stage B (ablation,
# SOC0 error, aged full-charge, SOH-estimator robustness), stage C (Tp, weights, timing).
# Same suite / seeds as logs/tase_util (183 scenarios x 10 seeds, base seed 42); that run is kept.
cd "$(dirname "$0")/../.."
O=logs/tase_g5fix
git rev-parse HEAD > $O/COMMIT
git status --short -- methods evaluation envs unit_test > $O/WORKTREE_STATUS
W=${W:-18}
B="python -m evaluation.benchmark --episodes 10 --workers $W"
FAM="tight switch mismatch combined degradation appload appload_tight"
echo "=== A: main $(date +%T)"; $B --out $O/main --families $FAM --policies AS-MF QoS-EPD BA-EPD BA-EPD+SOH \
  Lag-RLS 'DA-Lag-RLS (w=1000)' 'DA-Lag-RLS (w=4000)' 'DA-Lag-RLS (w=16000)' \
  'DARO w/o kappa' 'QoS-EPD (thr c)' 'BA-EPD+SOH (thr c)' --ref 'DA-Lag-RLS (w=16000)' 2>&1 | grep -v '^|'
echo "=== A: oracle $(date +%T)"; $B --out $O/oracle --families $FAM --policies Oracle 2>&1 | grep -v '^|'
echo "STAGE_A_DONE $(date +%T)"
echo "=== B: ablation $(date +%T)"; $B --out $O/ablation --families $FAM --ref 'DA-Lag-RLS (w=16000)' --policies \
  'DA-Lag-RLS (w=16000)' 'DARO w/o SOH est' 'DARO GT-SOH' 'DARO (full info)' 'DARO fixed lambda=0' \
  'DARO tier select' 'DARO w/o lambda' 'DARO w/o deg prices' 'DARO w/o deg planner' 'DARO w/o RLS' \
  'DARO w/o probe' 'DARO w/o eta' 'DARO w/o CD' 'DARO w/o QoS cost' 'DARO legacy fallback' \
  'DARO split power' 'DARO throughput c' 2>&1 | grep -v '^|'
echo "=== B: soc0 error (BMS initial SOC ~ U(+-2%)) $(date +%T)"; $B --out $O/soc0err --families $FAM \
  --set bms_soc0_err=0.02 --ref 'DA-Lag-RLS (w=16000)' --policies BA-EPD+SOH Lag-RLS 'DA-Lag-RLS (w=16000)' \
  'DARO w/o SOH est' 'DARO GT-SOH' 2>&1 | grep -v '^|'
echo "=== B: aged battery, full charge $(date +%T)"; python -m evaluation.robust_aged_full --workers $W --out $O/aged_full > $O/aged_full.log 2>&1
echo "=== B: SOH estimator robustness $(date +%T)"; python -m evaluation.soh_robustness $W $O/soh_estimator > $O/soh_estimator.log 2>&1
echo "=== C: planner period $(date +%T)"; $B --out $O/tp --families $FAM --ref 'DA-Lag-RLS (w=16000)' --policies \
  'DA-Lag-RLS (w=16000)' 'DARO Tp=1' 'DARO Tp=2' 'DARO Tp=5' 'DARO Tp=20' 'DARO Tp=30' 'DARO Tp=60' 'DARO Tp=inf' 2>&1 | grep -v '^|'
WE=$(python3 -c "print(3/5.23)")
declare -A SETS=(
  [wT_x0.5]="w_time=0.5" [wT_x2]="w_time=2.0"
  [wE_x0.5]="w_energy=$(python3 -c "print(0.5*$WE)")" [wE_x2]="w_energy=$(python3 -c "print(2*$WE)")"
  [wQ_x0.5]="w_qos=1.5" [wQ_x2]="w_qos=6.0"
  [wR_x0.5]="w_reserve=2.5" [wR_x2]="w_reserve=10.0"
)
for name in wT_x0.5 wT_x2 wE_x0.5 wE_x2 wQ_x0.5 wQ_x2 wR_x0.5 wR_x2; do
  echo "=== C: weights $name: ${SETS[$name]} $(date +%T)"
  $B --out $O/weights/$name --families $FAM --set ${SETS[$name]} --ref 'DA-Lag-RLS (w=16000)' \
    --policies AS-MF QoS-EPD BA-EPD BA-EPD+SOH 'DA-Lag-RLS (w=16000)' 2>&1 | grep -v '^|'
done
echo "=== C: decision timing (single process, idle machine) $(date +%T)"
python -m evaluation.planner_timing --every 8 --out $O/timing.json \
  --policies 'DA-Lag-RLS (w=16000)' Lag-RLS BA-EPD+SOH 'DARO Tp=1' > $O/timing.log 2>&1
echo "STAGE_BC_DONE $(date +%T)"
