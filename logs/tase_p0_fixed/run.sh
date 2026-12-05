#!/bin/bash
# Corrected benchmark (T-ASE P0). 159 scenarios x 10 seeds (base seed 42, seed = 42 + 1000 k + i),
# same suite and seeds as logs/paper/benchmark_events. Historical logs are not touched.
cd "$(dirname "$0")/../.."
git rev-parse HEAD > logs/tase_p0_fixed/COMMIT
W=18
B="python -m evaluation.benchmark --episodes 10 --workers $W"
echo "=== main"; $B --out logs/tase_p0_fixed/main --policies AS-MF QoS-EPD BA-EPD BA-EPD+SOH SOH-Grid \
  Lag-RLS 'DA-Lag-RLS (w=1000)' 'DA-Lag-RLS (w=4000)' 'DA-Lag-RLS (w=16000)' 'DARO legacy fallback' 2>&1 | grep -v '^|'
echo "=== ablation"; $B --out logs/tase_p0_fixed/ablation --policies 'DA-Lag-RLS (w=16000)' \
  'DARO w/o SOH est' 'DARO GT-SOH' 'DARO (full info)' 'DARO fixed lambda=0' 'DARO tier select' \
  'DARO w/o lambda' 'DARO w/o deg prices' 'DARO w/o deg planner' 'DARO w/o RLS' 'DARO w/o probe' \
  'DARO w/o eta' 'DARO w/o CD' 'DARO w/o QoS cost' 'DARO Tp=1' 'DARO Tp=inf' 2>&1 | grep -v '^|'
echo "=== soc0 error (robustness: BMS initial SOC ~ U(+-2%))"; $B --out logs/tase_p0_fixed/soc0err \
  --set bms_soc0_err=0.02 --policies BA-EPD+SOH SOH-Grid Lag-RLS 'DA-Lag-RLS (w=16000)' 'DARO w/o SOH est' 'DARO GT-SOH' 2>&1 | grep -v '^|'
echo "=== oracle reference"; $B --out logs/tase_p0_fixed/oracle --policies Oracle 2>&1 | grep -v '^|'
echo ALL_DONE
