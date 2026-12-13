#!/usr/bin/env bash
# Fetch the Arc* event-corner detector (Alzugaray & Chli, "Asynchronous Corner Detection and
# Tracking for Event Cameras in Real Time", IEEE RA-L 2018; github.com/ialzugaray/arc_star_ros,
# MIT License) into third_party/, pinned to commit 9352d4e.
# One change, written to third_party/PATCH.diff: the hard-coded sensor size (DAVIS240, 240x180)
# is set to the DAVIS346 size of the EVIS recordings (346x260). Nothing else is changed; the
# detector parameters (filter_threshold_ = 50 ms, arc thresholds) are the published ones.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TP="$HERE/third_party"
URL=https://github.com/ialzugaray/arc_star_ros
REV=9352d4eb99d2b57dc717aeebdd36eb7b293b7318
rm -rf "$TP"; mkdir -p "$TP"
git clone -q "$URL" "$TP/repo"
git -C "$TP/repo" checkout -q "$REV"
git -C "$TP/repo" rev-parse HEAD > "$TP/COMMIT"
cp "$TP/repo/LICENSE" "$TP/LICENSE"
H="$TP/repo/arc_star/include/acd/arc_star_detector.h"
( cd "$TP/repo" && sha256sum arc_star/include/acd/arc_star_detector.h arc_star/src/arc_star_detector.cc ) > "$TP/SHA256SUMS.orig"
cp "$H" "$TP/arc_star_detector.h.orig"
sed -i -e 's/kSensorWidth_ = 240;/kSensorWidth_ = 346;/' -e 's/kSensorHeight_= 180;/kSensorHeight_= 260;/' "$H"
grep -q 'kSensorWidth_ = 346' "$H" && grep -q 'kSensorHeight_= 260' "$H"
diff -u "$TP/arc_star_detector.h.orig" "$H" > "$TP/PATCH.diff" || true
echo "Arc* sources at $TP/repo ($(cat "$TP/COMMIT"))"
