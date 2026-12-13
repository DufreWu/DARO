#!/usr/bin/env bash
# FA-Harris exploratory profiling on the Orin NX (run as root from ~/daro_profiling):
#   sudo -S bash orin/run_fa_campaign.sh alone|concurrent|dense [khz-list]
# alone:      FA-Harris only, capacity + paced (25 Hz), low/medium/high s7, six speed plateaus
# concurrent: FA-Harris paced together with APP-OP paced (CPU mapping; not run: APP-OP became legacy)
# dense:      FA-Harris only, extra frequencies given as the second argument
set -u
WHAT="$1"
cd "$(dirname "$0")/.."
FA=orin/fa_harris/build/fa_harris_replay
OPC=orin/app_op/build/app_op_replay
OPG=orin/app_op/build_gpu/app_op_replay
SEGS=0:60,60:60,120:60,180:60,240:60,300:60
mkdir -p raw/fa
run() {  # rec khz mode out [extra...]
  local rec="$1" khz="$2" mode="$3" out="$4"; shift 4
  python3 orin/profile_orin.py run --harness "$FA" --bin "rec/${rec}_ts.bin" --khz "$khz" --segments "$SEGS" \
    --mode "$mode" --repeat 3 --idle-s 0 --batch-dir "raw/fa/batches/$out" --out "raw/fa/$out.csv" "$@" \
    >> "raw/fa/$out.log" 2>&1
}
case "$WHAT" in
  alone)
    for c in low medium high; do for m in capacity paced; do
      run ${c}_s7_sub 499200,960000,1420800,1984000 $m fa_${c}_s7_$m; done; done ;;
  resume1)   # after the NaN progress-line crash: rest of low capacity, then everything else
    run low_s7_sub 1420800,1984000 capacity fa_low_s7_capacity
    run low_s7_sub 499200,960000,1420800,1984000 paced fa_low_s7_paced
    for c in medium high; do for m in capacity paced; do
      run ${c}_s7_sub 499200,960000,1420800,1984000 $m fa_${c}_s7_$m; done; done ;;
  dense)
    for c in low medium high; do for m in capacity paced; do
      run ${c}_s7_sub "$2" $m fa_${c}_s7_${m}_dense; done; done ;;
  concurrent)
    for c in medium high; do
      run ${c}_s7_sub 960000,1420800,1984000 paced fa_${c}_s7_co_cpu --co-harness $OPC --co-bin rec/${c}_s7_sub.bin --co-of cpu
    done ;;
esac
echo "fa campaign $WHAT done $(date +%T)"
