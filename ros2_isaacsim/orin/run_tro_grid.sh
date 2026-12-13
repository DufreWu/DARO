#!/usr/bin/env bash
# TRO motivation grid on the Orin NX (CPU only; run as root from ~/daro_profiling):
#   sudo -S bash orin/run_tro_grid.sh <rec> [repeats]      rec = tro_low_s7 | tro_medium_s7 | tro_high_s7
# APP-1 image reconstruction [23] under the TRO application model (R = 30 batches/s, size-1 drop-oldest
# slot, race-to-idle), pinned to cluster 0. TRO grid: 20 speeds 0.25..5.0 m/s (one 60-batch window of
# 40 ms recorder batches per speed plateau of the TRO ladder recording) x 11 frequencies 0.5..2.0 GHz.
set -u
REC="$1"
REP="${2:-3}"
KHZ=499200,652800,806400,960000,1113600,1267200,1420800,1574400,1728000,1881600,1984000
cd "$(dirname "$0")/.."
SEGS=$(python3 -c "print(','.join('%d:60' % (60 * i) for i in range(20)))")
mkdir -p raw/tro_grid
python3 orin/profile_orin.py run --harness orin/tro_hpf/pinned.sh --bin "rec/${REC}_ts.bin" --khz "$KHZ" \
  --segments "$SEGS" --mode paced --rate 30 --repeat "$REP" --idle-s 0 \
  --batch-dir "raw/tro_grid/batches/hpf_${REC}" --out "raw/tro_grid/hpf_${REC}.csv" >> "raw/tro_grid/hpf_${REC}.log" 2>&1
echo "tro grid $REC done $(date +%T)"
