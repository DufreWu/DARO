#!/usr/bin/env bash
# FARMS event-based optical flow, exploratory screening on the Orin NX (CPU only; run as root
# from ~/daro_profiling):   sudo -S bash orin/run_farms_campaign.sh alone|concurrent
# alone:      FARMS only, capacity + paced (25 Hz), medium s7, speed plateaus 0..4 m/s
#             (about 0.5k / 20k / 34k / 47k / 63k events per batch), 20 batches each
# concurrent: FARMS paced together with FA-Harris paced (APP-CD) on the same batches
set -u
WHAT="$1"
cd "$(dirname "$0")/.."
FL=orin/farms_flow/build/farms_replay
FA=orin/fa_harris/build/fa_harris_replay
SEGS=0:20,60:20,120:20,180:20,240:20
mkdir -p raw/farms
run() {  # rec khz mode out [extra...]
  local rec="$1" khz="$2" mode="$3" out="$4"; shift 4
  python3 orin/profile_orin.py run --harness "$FL" --bin "rec/${rec}_ts.bin" --khz "$khz" --segments "$SEGS" \
    --mode "$mode" --repeat 3 --idle-s 0 --batch-dir "raw/farms/batches/$out" --out "raw/farms/$out.csv" "$@" \
    >> "raw/farms/$out.log" 2>&1
}
case "$WHAT" in
  alone)
    for m in capacity paced; do
      run medium_s7_sub 499200,1113600,1984000 $m farms_medium_s7_$m; done ;;
  concurrent)
    run medium_s7_sub 1113600,1984000 paced farms_medium_s7_co_fa \
      --co-harness $FA --co-bin rec/medium_s7_sub_ts.bin --co-of cpu ;;
esac
echo "farms campaign $WHAT done $(date +%T)"
