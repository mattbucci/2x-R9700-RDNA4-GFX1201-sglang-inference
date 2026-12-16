#!/usr/bin/env bash
# Decode graphs on the sliding-window presets follow the request slots, 8 at most, read from the launcher's dry-run
# command line: laguna and north-mini capture --cuda-graph-max-bs-decode min(slots, 8), and an EXTRA_ARGS value wins.
# LAUNCH_SH selects the launcher under test (default scripts/launch.sh). A preset that cannot print a command line
# on this host (no checkpoint) is skipped.
set -uo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
launch="${LAUNCH_SH:-$repo_dir/scripts/launch.sh}"
fail=0; ran=0

line() {  # <preset> [ENV=VAL ...] -> the dry-run command line
    local preset=$1; shift
    env -u EXTRA_ARGS -u _ENV_MAX_RUNNING "$@" LAUNCH_DRY_RUN=1 bash "$launch" "$preset" 2>&1 | grep 'launch dry-run'
}
graphs() {  # every --cuda-graph-max-bs-decode value on a command line, space separated
    grep -o -E -- '--cuda-graph-max-bs-decode [0-9]+' <<<"$1" | awk '{printf "%s%s", sep, $2; sep=" "}'
}
expect() {  # <preset> <name> <expected values> [ENV=VAL ...]
    local preset=$1 name=$2 want=$3; shift 3
    local got; got=$(graphs "$(line "$preset" "$@")")
    if [ "$got" = "$want" ]; then echo "ok   $preset, $name: [$got]"; else echo "FAIL $preset, $name: graphs [$got], expected [$want]"; fail=1; fi
}

for preset in laguna north-mini; do
    if [ -z "$(line "$preset")" ]; then
        echo "skip $preset: no dry-run command line on this host"
        continue
    fi
    ran=$((ran + 1))
    expect "$preset" "preset default (8 slots)" "8"
    expect "$preset" "4 slots" "4" _ENV_MAX_RUNNING=4
    expect "$preset" "1 slot" "1" _ENV_MAX_RUNNING=1
    expect "$preset" "16 slots" "8" _ENV_MAX_RUNNING=16
    expect "$preset" "one-request graph asked" "1" EXTRA_ARGS="--cuda-graph-max-bs-decode 1"
done
[ "$fail" = 0 ] && echo "decode graph slots: all checks passed ($ran presets)"
exit $fail
