#!/usr/bin/env bash
# Export one TRO-ladder EVIS recording to DAROEV2 for the Orin: per speed plateau (0.25..5.0 m/s,
# 8 s each from t = 6 + 8 i) the 60 recorder batches (2.4 s) starting 4 s into the plateau.
#   bash ros2_isaacsim/orin/tro_ladder_export.sh <complexity>     (from the repository root)
set -eu
C="$1"
D=logs/cosim/tro_ladder/${C}_s7
PY=/home/chenwu/miniconda3/envs/env_isaacsim/bin/python
RANGES=$(python3 - "$D/batches.csv" <<'PYEOF'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
t = [float(x['t_start']) for x in r]
out = []
for i in range(20):
    t0 = 6 + 8 * i + 4.0
    k = next(j for j, x in enumerate(t) if x >= t0 - 1e-9)
    out.append(f'{k}:60')
print(','.join(out))
PYEOF
)
mkdir -p logs/orin_profiling/recordings
$PY ros2_isaacsim/orin/profile_orin.py export --h5 "$D/events.h5" --batches-csv "$D/batches.csv" \
  --out logs/orin_profiling/recordings/tro_${C}_s7_ts.bin --ranges "$RANGES" --with-ts
