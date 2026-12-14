#!/bin/bash
# T-ASE revision P0-2/P0-3: SOH-Greedy baseline (4 safety margins) and DARO with fixed
# energy prices. Same suite / seeds as logs/tase_g5fix (183 scenarios incl. appload, 10 seeds,
# base seed 42), so the rows pair with logs/tase_g5fix/{main,ablation}/raw.jsonl.
cd "$(dirname "$0")/../.."
O=logs/tase_rev_p0
git rev-parse HEAD > $O/COMMIT
git status --short -- methods evaluation envs unit_test > $O/WORKTREE_STATUS
W=${W:-18}
FAM="tight switch mismatch combined degradation appload appload_tight"
python -m evaluation.benchmark --episodes 10 --workers $W --out $O/main --families $FAM \
  --ref 'DA-Lag-RLS (w=16000)' --policies 'SOH-Greedy' 'SOH-Greedy eps=0.1' 'SOH-Greedy eps=0.2' \
  'SOH-Greedy eps=0.3' 'DARO fixed lambda=0.1' 'DARO fixed lambda=0.35' 'DARO fixed lambda=1' \
  'DARO fixed lambda=3' 'DARO fixed lambda=10' 2>&1 | grep -v '^|'
python -m evaluation.tase_rev_p0 > $O/analysis.log 2>&1
