#!/usr/bin/env bash
# The inkling2 preset's checkpoint level, read from the launcher's dry-run command line:
#   up to 4 request slots   --hybrid-cache-checkpoints-level 3
#   above 4 request slots   no flag (SGLang's level 2; the production command line)
#   EXTRA_ARGS with a level that level, once, at any slot count
# LAUNCH_SH selects the launcher under test (default scripts/launch.sh). Skips where the preset cannot print a
# command line (no checkpoint on this host).
set -uo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
launch="${LAUNCH_SH:-$repo_dir/scripts/launch.sh}"
fail=0

line() {  # [ENV=VAL ...] -> the dry-run command line
    env -u EXTRA_ARGS -u _ENV_MAX_RUNNING "$@" LAUNCH_DRY_RUN=1 bash "$launch" inkling2 2>&1 | grep 'launch dry-run'
}
levels() {  # the levels on a command line, space separated
    grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+' <<<"$1" | awk '{printf "%s%s", sep, $2; sep=" "}'
}
expect() {  # <name> <expected levels> [ENV=VAL ...]
    local name=$1 want=$2; shift 2
    local got; got=$(levels "$(line "$@")")
    if [ "$got" = "$want" ]; then echo "ok   $name: [$got]"; else echo "FAIL $name: levels [$got], expected [$want]"; fail=1; fi
}

if [ -z "$(line)" ]; then
    echo "skip: the inkling2 preset prints no dry-run command line on this host"
    exit 0
fi
expect "preset default (4 slots)" "3"
expect "2 slots" "3" _ENV_MAX_RUNNING=2
expect "5 slots" "" _ENV_MAX_RUNNING=5
expect "32 slots with the production flags" "" _ENV_MAX_RUNNING=32 \
    EXTRA_ARGS="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"
expect "level 2 asked at 4 slots" "2" EXTRA_ARGS="--hybrid-cache-checkpoints-level 2"
expect "level 3 asked at 32 slots" "3" _ENV_MAX_RUNNING=32 EXTRA_ARGS="--hybrid-cache-checkpoints-level 3"
[ "$fail" = 0 ] && echo "inkling2 checkpoint level: all checks passed"
exit $fail
