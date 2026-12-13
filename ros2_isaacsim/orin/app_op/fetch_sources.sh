#!/usr/bin/env bash
# Copy the ORIGINAL APP-OP stage sources (rover perception packages, CeCILL / BSD licences)
# into third_party/ without modification. Usage: fetch_sources.sh [catkin_ws/src]
set -euo pipefail
SRC="${1:-$HOME/Documents/Gitlab/catkin_ws_chen/src}"
RM="$SRC/resource-management-ros-packages"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TP="$HERE/third_party"
rm -rf "$TP"; mkdir -p "$TP"
for p in edge_image denoising_filling distance_surface optical_flow; do
  mkdir -p "$TP/$p/src"
  cp -r "$RM/chen_appl_$p/include" "$TP/$p/"
  cp "$RM/chen_appl_$p/LICENSE" "$TP/$p/" 2>/dev/null || true
done
cp "$RM/chen_appl_edge_image/src/edges_cpu.cpp"                 "$TP/edge_image/src/"
cp "$RM/chen_appl_denoising_filling/src/denoising_filling_cpu.cpp" "$TP/denoising_filling/src/"
cp "$RM/chen_appl_distance_surface/src/distance_surface_cpu.cpp"   "$TP/distance_surface/src/"
cp "$RM/chen_appl_optical_flow/src/optical_flow_cpu.cpp" "$RM/chen_appl_optical_flow/src/optical_flow_gpu.cpp" \
   "$TP/optical_flow/src/"
mkdir -p "$TP/flowfilter"
cp -r "$SRC/optical-flow-filter/include" "$SRC/optical-flow-filter/src" "$SRC/optical-flow-filter/LICENSE" "$TP/flowfilter/"
( cd "$TP" && find . -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.cu' \) -print0 \
    | sort -z | xargs -0 sha256sum ) > "$TP/SHA256SUMS"
echo "sources copied to $TP ($(wc -l < "$TP/SHA256SUMS") files)"
