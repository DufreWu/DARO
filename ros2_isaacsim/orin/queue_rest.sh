#!/usr/bin/env bash
# Runs after the s7 + k1 campaign: controller calibration (s8), validation (s9), GPU mapping (s7).
cd "$(dirname "$0")/.."
while pgrep -f "orin/run_campaign.sh" > /dev/null; do sleep 20; done
for spec in "s8 cpu" "s9 cpu" "s7 gpu"; do
  while [ ! -f "rec/high_${spec%% *}_sub.bin" ]; do sleep 30; done
  bash orin/run_campaign2.sh $spec
done
echo "queue done $(date +%T)"
