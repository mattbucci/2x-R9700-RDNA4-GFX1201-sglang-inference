#!/usr/bin/env bash
# The nemotron-omni preset's checkpoint level, read from the launcher's dry-run command line:
#   no_buffer (the preset)               --hybrid-cache-checkpoints-level 3
#   MAMBA_CACHE_STRATEGY=extra_buffer    no flag (SGLang's level)
#   EXTRA_ARGS with a level              that level, once
# LAUNCH_SH selects the launcher under test (default scripts/launch.sh). Skips where the preset cannot print a
# command line (no checkpoint on this host).
set -uo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
launch="${LAUNCH_SH:-$repo_dir/scripts/launch.sh}"
fail=0

line() {  # [ENV=VAL ...] -> the dry-run command line
    env -u EXTRA_ARGS -u MAMBA_CACHE_STRATEGY "$@" LAUNCH_DRY_RUN=1 bash "$launch" nemotron-omni 2>&1 | grep 'launch dry-run'
}
flags() {  # the cache strategy and the levels on a command line
    grep -o -E -- '--mamba-radix-cache-strategy [a-z_]+|--hybrid-cache-checkpoints-level [0-9]+' <<<"$1" | awk '{printf "%s%s", sep, $2; sep=" "}'
}
expect() {  # <name> <expected strategy and levels> [ENV=VAL ...]
    local name=$1 want=$2; shift 2
    local got; got=$(flags "$(line "$@")")
    if [ "$got" = "$want" ]; then echo "ok   $name: [$got]"; else echo "FAIL $name: [$got], expected [$want]"; fail=1; fi
}

if [ -z "$(line)" ]; then
    echo "skip: the nemotron-omni preset prints no dry-run command line on this host"
    exit 0
fi
expect "preset default" "no_buffer 3"
expect "extra_buffer" "extra_buffer" MAMBA_CACHE_STRATEGY=extra_buffer
expect "level 2 asked" "2 no_buffer" EXTRA_ARGS="--hybrid-cache-checkpoints-level 2"
[ "$fail" = 0 ] && echo "nemotron-omni checkpoint level: all checks passed"
exit $fail
