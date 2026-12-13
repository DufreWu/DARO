#!/bin/bash
# P0-G5 fix check on VALIDATION data only (aged_full validation grid, seeds 60000+; standard
# suite with the validation seed 2024). Fixed vs. pre-fix (soh_gate=0 lag_budget_guard=0).
cd "$(dirname "$0")/../.."
O=logs/tase_util/g5val2
POL=('QoS-EPD' 'BA-EPD+SOH' 'Lag-RLS' 'DA-Lag-RLS (w=16000)' 'DARO w/o SOH est' 'DARO GT-SOH')
git rev-parse HEAD > $O.COMMIT; git diff -- methods evaluation unit_test > $O.diff
for n in fix; do
  extra="soh_gate=1 lag_budget_guard=1 lag_rls_antiwindup=1"; [ $n = old ] && extra="soh_gate=0 lag_budget_guard=0"
  echo "=== aged_full val $n $(date +%T)"
  python -m evaluation.robust_aged_full --val --episodes 3 --workers 18 --out $O/aged_$n --policies "${POL[@]}" --set $extra
  echo "=== standard+appload val (seed 2024) $n $(date +%T)"
  python -m evaluation.benchmark --episodes 2 --workers 18 --seed 2024 --out $O/std_$n \
    --families tight switch mismatch combined degradation appload appload_tight \
    --ref 'DA-Lag-RLS (w=16000)' --policies "${POL[@]}" --set $extra 2>&1 | grep -v '^|'
done
echo G5VAL_DONE $(date +%T)
