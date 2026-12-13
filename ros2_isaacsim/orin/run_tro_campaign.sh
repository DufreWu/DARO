#!/usr/bin/env bash
# TRO APP-1 (image reconstruction [23], Scheerlinck high-pass filter, upstream code unchanged)
# under the TRO application model on the Orin NX (CPU only; run as root from ~/daro_profiling):
#   sudo -S bash orin/run_tro_campaign.sh capacity|paced [khz-list] [medium_s7|high_s7]
# Events are re-batched by timestamp at R = 30 batches/s (no events removed); paced mode uses a
# size-1 drop-oldest input slot and a race-to-idle worker (TRO Sec. II-A). seed-7 recording (medium/high),
# six speed plateaus 0..5 m/s (60 x 40 ms of events each = 72 batches at 30/s), 3 repeats.
set -u
WHAT="$1"
REC="${3:-medium_s7}"
KHZ="${2:-499200,806400,1113600,1420800,1728000,1984000}"
cd "$(dirname "$0")/.."
H=orin/tro_hpf/build/tro_hpf_replay
SEGS=0:60,60:60,120:60,180:60,240:60,300:60
mkdir -p raw/tro
python3 orin/profile_orin.py run --harness "$H" --bin rec/${REC}_sub_ts.bin --khz "$KHZ" --segments "$SEGS" \
  --mode "$WHAT" --rate 30 --repeat 3 --idle-s 0 --batch-dir "raw/tro/batches/hpf_${REC}_$WHAT" \
  --out "raw/tro/hpf_${REC}_$WHAT.csv" >> "raw/tro/hpf_${REC}_$WHAT.log" 2>&1
echo "tro campaign $REC $WHAT done $(date +%T)"
