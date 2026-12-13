#!/usr/bin/env bash
# Fetch FARMS event-based optical flow (Akolkar, Ieng, Benosman, "Real-time high speed motion
# prediction using fast aperture-robust event-driven visual flow", IEEE TPAMI 2020) into
# third_party/, pinned to commit 65e8676. The repository has NO LICENSE file: its sources are
# fetched, never committed (third_party/ is gitignored).
# One change, written to third_party/PATCH.diff: in include/vFlow.h the first "private:" becomes
# "public:" so that the harness can call computeLocalFlow()/computeTrueFlow() per event. No
# statement of the algorithm is changed.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TP="$HERE/third_party"
URL=https://github.com/himstien/aperture-robust-multiscale-optical-flow
REV=65e8676
rm -rf "$TP"; mkdir -p "$TP"
git clone -q "$URL" "$TP/repo"
git -C "$TP/repo" checkout -q "$REV"
git -C "$TP/repo" rev-parse HEAD > "$TP/COMMIT"
( cd "$TP/repo" && sha256sum include/*.h src/*.cpp ) > "$TP/SHA256SUMS.orig"
cp "$TP/repo/include/vFlow.h" "$TP/vFlow.h.orig"
python3 - "$TP/repo/include/vFlow.h" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
assert s.count("private:") == 1
open(p, "w").write(s.replace("private:", "public:   // harness access (was private)"))
PY
diff -u "$TP/vFlow.h.orig" "$TP/repo/include/vFlow.h" > "$TP/PATCH.diff" || true
echo "FARMS sources at $TP/repo ($(cat "$TP/COMMIT"))"
