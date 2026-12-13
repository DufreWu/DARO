#!/usr/bin/env bash
# Fetch the TRO APP-1 image reconstruction (Scheerlinck, Barnes, Mahony, "Continuous-time
# intensity estimation using event cameras", ACCV 2018; TRO ref. [23]) -- pure event
# reconstruction (high-pass filter) of github.com/cedric-scheerlinck/dvs_image_reconstruction,
# MIT License, pinned to commit 49c2244. No source file is changed; ROS, dynamic_reconfigure,
# cv_bridge, image_transport and glog are replaced by header shims (shim/).
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TP="$HERE/third_party"
URL=https://github.com/cedric-scheerlinck/dvs_image_reconstruction
REV=49c224467a199a81388e31f27ff0ff953dab001a
rm -rf "$TP"; mkdir -p "$TP"
git clone -q "$URL" "$TP/repo"
git -C "$TP/repo" checkout -q "$REV"
git -C "$TP/repo" rev-parse HEAD > "$TP/COMMIT"
cp "$TP/repo/LICENSE" "$TP/LICENSE"
( cd "$TP/repo/pure_event_reconstruction" && sha256sum src/pure_event_reconstruction.cpp \
    include/pure_event_reconstruction/pure_event_reconstruction.h cfg/pure_event_reconstruction.cfg ) > "$TP/SHA256SUMS"
echo "dvs_image_reconstruction at $TP/repo ($(cat "$TP/COMMIT"))"
