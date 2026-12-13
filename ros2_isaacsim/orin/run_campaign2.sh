#!/usr/bin/env bash
# Orin NX APP-OP profiling campaign (run as root on the Orin, from ~/daro_profiling):
#   sudo -S bash orin/run_campaign.sh <set> [mapping]
# set: s7 (plant calibration), s8 (controller calibration), s9 (validation), k1 (extreme)
# mapping: cpu (all four stages on the CPU) | gpu (optical flow on the GPU, launch-file mapping)
# Recordings: rec/<complexity>_<set>_sub.bin = the six speed plateaus (0..5 m/s), 60 batches each.
set -u
SET="$1"; MAP="${2:-cpu}"
cd "$(dirname "$0")/.."
H=orin/app_op/build/app_op_replay
[ "$MAP" = gpu ] && H=orin/app_op/build_gpu/app_op_replay
KHZ_ALL=499200,652800,806400,960000,1036800,1113600,1267200,1420800,1574400,1728000,1881600,1984000
KHZ_CTRL=499200,806400,1113600,1420800,1728000,1984000
KHZ_VAL=499200,806400,960000,1113600,1420800,1984000
KHZ_GPU=499200,1113600,1984000
SEGS=0:60,60:60,120:60,180:60,240:60,300:60
mkdir -p raw/batches
run() {  # rec khz segs mode idle_s
  python3 orin/profile_orin.py run --harness "$H" --of "$MAP" --bin "rec/$1.bin" --khz "$2" --segments "$3" \
    --mode "$4" --repeat 3 --idle-s "$5" --batch-dir "raw/batches/${MAP}_$1_$4" --out "raw/${MAP}_$1_$4.csv" \
    >> "raw/${MAP}_$1_$4.log" 2>&1
}
KHZ=$KHZ_ALL; IDLE=3
[ "$SET" = s8 ] && { KHZ=$KHZ_CTRL; IDLE=0; }
[ "$SET" = s9 ] && { KHZ=$KHZ_VAL; IDLE=0; }
[ "$MAP" = gpu ] && { KHZ=$KHZ_GPU; IDLE=0; }
case "$SET" in
  s7|s8|s9) for c in low medium high; do for m in capacity paced; do run ${c}_${SET}_sub $KHZ $SEGS $m $IDLE; done; done ;;
  k1)       for m in capacity paced; do run k1_extreme $KHZ_ALL 20:60,120:60,200:60 $m 0; done ;;
esac
echo "campaign $SET $MAP done $(date +%T)"
