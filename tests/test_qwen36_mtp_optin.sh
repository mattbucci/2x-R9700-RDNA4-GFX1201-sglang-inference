#!/usr/bin/env bash
# QWEN36_MTP_STEPS on the two Qwen3.6 presets, read from the launcher's dry-run command line:
#   unset or 0            no speculative flag
#   2 on an FP8 build     NEXTN, 2 steps, 3 draft tokens; qwen36-27b also moves to fraction 0.91 and a 163,840 context
#   4, or a non-FP8 build the launcher refuses
# LAUNCH_SH selects the launcher under test; MODELS_DIR the checkpoints. Skips where the FP8 builds are absent.
set -uo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
launch="${LAUNCH_SH:-$repo_dir/scripts/launch.sh}"; models="${MODELS_DIR:-$HOME/AI/models}"
fail=0
run() { env -u EXTRA_ARGS "$@" LAUNCH_DRY_RUN=1 bash "$launch" "$preset" 2>&1; }
flags() { grep 'launch dry-run' | grep -o -E -- '--context-length [0-9]+|--mem-fraction-static [0-9.]+|--speculative-(algorithm|num-steps|num-draft-tokens) [A-Z0-9]+' | awk '{printf "%s%s", sep, $2; sep=" "}'; }
expect() {  # <name> <expected> [ENV=VAL ...]
    local name=$1 want=$2; shift 2
    local got; got=$(run "$@" | flags)
    if [ "$got" = "$want" ]; then echo "ok   $preset $name: [$got]"; else echo "FAIL $preset $name: [$got], expected [$want]"; fail=1; fi
}
refuse() {  # <name> [ENV=VAL ...]
    local name=$1; shift
    if run "$@" | grep -q 'launch dry-run'; then echo "FAIL $preset $name: printed a command line"; fail=1; else echo "ok   $preset $name: refused"; fi
}
ran=0
for pair in qwen36-moe:Qwen3.6-35B-A3B-FP8:262144:0.85 qwen36-27b:Qwen3.6-27B-FP8:163840:0.91; do
    IFS=: read -r preset dir ctx mem <<<"$pair"
    [ -f "$models/$dir/config.json" ] || { echo "skip $preset: no FP8 build on this host"; continue; }
    ran=1
    expect "unset" "262144 0.85" MODEL="$models/$dir"
    expect "0" "262144 0.85" MODEL="$models/$dir" QWEN36_MTP_STEPS=0
    expect "2 steps" "$ctx $mem NEXTN 2 3" MODEL="$models/$dir" QWEN36_MTP_STEPS=2
    refuse "4 steps" MODEL="$models/$dir" QWEN36_MTP_STEPS=4
done
[ $ran = 1 ] && [ $fail = 0 ] && echo "qwen36 MTP opt-in: all checks passed"
exit $fail
