#!/usr/bin/env bash
# The qwen36-moe preset's recurrent-state slots, read from the launcher's dry-run command line:
#   preset default (8 request slots)   8 state slots (the server runs one request at a time)
#   --max-running 2 / 3 / 4            12 / 17 / 22 (five per request slot plus two)
#   --max-running 5                    8 (the rule covers 2 to 4)
#   EXTRA_ARGS with a slot count       that count last, so it wins
# LAUNCH_SH selects the launcher under test (default scripts/launch.sh). Skips where the preset cannot print a
# command line (no checkpoint on this host).
set -uo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
launch="${LAUNCH_SH:-$repo_dir/scripts/launch.sh}"
fail=0

slots() {  # [launcher args...] -> the state-slot counts on the dry-run command line, in order
    env -u MAMBA_CACHE_STRATEGY EXTRA_ARGS="${EXTRA:-}" LAUNCH_DRY_RUN=1 bash "$launch" qwen36-moe "$@" 2>&1 | grep 'launch dry-run' |
        grep -o -E -- '--max-mamba-cache-size [0-9]+' | awk '{printf "%s%s", sep, $2; sep=" "}'
}
expect() {  # <name> <expected counts> [launcher args...]
    local name=$1 want=$2; shift 2
    local got; got=$(slots "$@")
    if [ "$got" = "$want" ]; then echo "ok   $name: [$got]"; else echo "FAIL $name: [$got], expected [$want]"; fail=1; fi
}

if [ -z "$(slots)" ]; then
    echo "skip: the qwen36-moe preset prints no dry-run command line on this host"
    exit 0
fi
expect "preset default" "8"
expect "2 request slots" "12" --max-running 2
expect "3 request slots" "17" --max-running 3
expect "4 request slots" "22" --max-running 4
expect "5 request slots" "8" --max-running 5
EXTRA="--max-mamba-cache-size 9" expect "EXTRA_ARGS wins" "8 9" --max-running 3
exit $fail
