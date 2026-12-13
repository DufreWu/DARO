#!/bin/bash
# Stage A (utilization compute-power model + application-load estimation, commit in COMMIT).
# 159 standard + 24 application-load scenarios x 10 seeds (base seed 42, seed = 42 + 1000 k + i).
# Previous results (table compute model) stay in logs/tase_p0_fixed.
cd "$(dirname "$0")/../.."
git rev-parse HEAD > logs/tase_util/COMMIT
W=${W:-18}
B="python -m evaluation.benchmark --episodes 10 --workers $W"
FAM="tight switch mismatch combined degradation appload appload_tight"
echo "=== main"; $B --out logs/tase_util/main --families $FAM --policies AS-MF QoS-EPD BA-EPD BA-EPD+SOH \
  Lag-RLS 'DA-Lag-RLS (w=1000)' 'DA-Lag-RLS (w=4000)' 'DA-Lag-RLS (w=16000)' \
  'DARO w/o kappa' 'QoS-EPD (thr c)' 'BA-EPD+SOH (thr c)' --ref 'DA-Lag-RLS (w=16000)' 2>&1 | grep -v '^|'
echo "=== oracle reference"; $B --out logs/tase_util/oracle --families $FAM --policies Oracle 2>&1 | grep -v '^|'
echo STAGE_A_DONE
