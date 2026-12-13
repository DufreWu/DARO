#!/usr/bin/env bash
# Copy the FA-Harris CPU detector (Li et al., IROS 2019; chen_appl_fa_harris) into third_party/.
# Changes: the hard-coded sensor size (DAVIS240, 240x180) is set to the
# DAVIS346 size of the EVIS recordings (346x260), and a missing return statement (see below).
# The diff is written to third_party/PATCH.diff.
# The ROS node of chen_appl_fa_harris is NOT used: it duplicates every event of a message and
# its GPU path is a simplified placeholder, not FA-Harris. Usage: fetch_sources.sh [catkin_ws/src]
set -euo pipefail
SRC="${1:-$HOME/Documents/Gitlab/catkin_ws_chen/src}"
FA="$SRC/resource-management-ros-packages/chen_appl_fa_harris/include/fa_harris"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TP="$HERE/third_party"
rm -rf "$TP"; mkdir -p "$TP/orig" "$TP/include" "$TP/src"
cp "$FA/include/fa_harris_detector_cpu.h" "$TP/orig/"
cp "$FA/src/fa_harris_detector_cpu.cpp" "$TP/orig/"
( cd "$TP/orig" && sha256sum fa_harris_detector_cpu.h fa_harris_detector_cpu.cpp ) > "$TP/SHA256SUMS.orig"
sed -e 's/sensor_width_ = 240;/sensor_width_ = 346;/' -e 's/sensor_height_ = 180;/sensor_height_ = 260;/' \
    "$TP/orig/fa_harris_detector_cpu.h" > "$TP/include/fa_harris_detector_cpu.h"
# Bug fix (no algorithmic change): addNewEventToTimeSurface() is declared bool but returns nothing;
# its value is never used, but flowing off its end is undefined behaviour (recent GCC emits a trap).
python3 - "$TP/orig/fa_harris_detector_cpu.cpp" "$TP/src/fa_harris_detector_cpu.cpp" <<'PY'
import sys
s = open(sys.argv[1]).read()
a = "    const int pol = ep ? 1 : 0;\n    sae_[pol](ex, ey) = et;\n}"
assert s.count(a) == 1
open(sys.argv[2], 'w').write(s.replace(a, "    const int pol = ep ? 1 : 0;\n    sae_[pol](ex, ey) = et;\n    return true;\n}"))
PY
{ diff -u "$TP/orig/fa_harris_detector_cpu.h" "$TP/include/fa_harris_detector_cpu.h";
  diff -u "$TP/orig/fa_harris_detector_cpu.cpp" "$TP/src/fa_harris_detector_cpu.cpp"; } > "$TP/PATCH.diff" || true
grep -q 'sensor_width_ = 346' "$TP/include/fa_harris_detector_cpu.h"
echo "FA-Harris sources copied to $TP"
