#!/usr/bin/env bash
# APP-1 replay pinned to CPU cluster 0 (cpu 0-3, cpufreq policy0): TRO runs its applications on one
# quad-core cluster (TX2 A57) and scales that cluster's frequency.
exec taskset -c 0-3 "$(dirname "$0")/build/tro_hpf_replay" "$@"
