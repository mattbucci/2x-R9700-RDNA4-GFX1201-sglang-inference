#!/usr/bin/env bash
# CTX, MEM, CHUNKED and MAX_RUNNING reach the server command on every kind of preset; a flag wins over them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset CTX MEM CHUNKED MAX_RUNNING DECODE_STEPS
fail=0
dry() { env "$@" LAUNCH_DRY_RUN=1 PORT=23334 bash scripts/launch.sh $PRESET_ARGS 2>&1 | grep -a "launch dry-run" || true; }
expect() { [[ "$2" == *" $3 "* || "$2" == *" $3" ]] || { echo "FAIL $1: no '$3'"; fail=1; }; }
for p in nano qwen4 qwen38 qwen36-27b nemotron-omni laguna; do
    PRESET_ARGS=$p
    for prefix in "" _ENV_; do
        out=$(dry ${prefix}CTX=65536 ${prefix}MEM=0.77 ${prefix}CHUNKED=2048 ${prefix}MAX_RUNNING=3)
        for flag in "--context-length 65536" "--mem-fraction-static 0.77" "--chunked-prefill-size 2048" "--max-running-requests 3"; do
            expect "$p ${prefix:-plain}" "$out" "$flag"
        done
    done
done
PRESET_ARGS="qwen38 --mem-fraction 0.7"
expect "flag over environment" "$(dry MEM=0.5)" "--mem-fraction-static 0.7"
[[ $fail == 0 ]] && echo "launch overrides: all checks passed"
exit $fail
