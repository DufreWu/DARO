#!/usr/bin/env bash
# Arc* event-corner detector on the Orin NX (CPU only; run as root from ~/daro_profiling):
#   sudo -S bash orin/run_arc_campaign.sh capacity|paced [khz-list]
# medium seed-7 recording, six speed plateaus 0..5 m/s (60 batches each), 3 repeats.
# capacity first; paced (25 Hz release) only if capacity shows a feasible region.
set -u
WHAT="$1"
KHZ="${2:-499200,1113600,1984000}"
cd "$(dirname "$0")/.."
AR=orin/arc_star/build/arc_star_replay
SEGS=0:60,60:60,120:60,180:60,240:60,300:60
mkdir -p raw/arc
python3 orin/profile_orin.py run --harness "$AR" --bin rec/medium_s7_sub_ts.bin --khz "$KHZ" --segments "$SEGS" \
  --mode "$WHAT" --repeat 3 --idle-s 0 --batch-dir "raw/arc/batches/arc_medium_s7_$WHAT" \
  --out "raw/arc/arc_medium_s7_$WHAT.csv" >> "raw/arc/arc_medium_s7_$WHAT.log" 2>&1
echo "arc campaign $WHAT done $(date +%T)"
