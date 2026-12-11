#!/bin/bash
# Server readiness for the fleet and A/B drivers. Source it after common.sh; the launcher does not need it.
#
# wait_server_ready <server log> [server pid]
#   0  three consecutive /health 200 answers on $PORT
#   1  no readiness within BOOT_TIMEOUT seconds (default 720), or the server process is gone
#   2  the server log shows a GPU fault (GPU Hang, HW Exception, memory access fault)
#
# A GPU fault is reported at once because the process can outlive it: after a hang the scheduler sits in
# start-up without a word until the deadline, and the card may need scripts/gpu_recover.sh before the next boot,
# so a driver should stop its sweep on 2 and not go on to the next arm. A single 200 is not readiness: /health
# can answer before the warm-up request has finished. scripts/launch.sh ends in `exec`, so `$!` of a backgrounded
# launch is the server's own pid.
SERVER_FAULT_PATTERN='GPU Hang|HW Exception|Memory access fault'

wait_server_ready() {
    local log="$1" pid="${2:-}" port="${PORT:-23334}" ok=0 code deadline
    deadline=$(( $(date +%s) + ${BOOT_TIMEOUT:-720} ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if [ -f "$log" ] && grep -a -q -E "$SERVER_FAULT_PATTERN" "$log"; then
            echo "  (GPU fault in the server log: $(grep -a -m1 -o -E "($SERVER_FAULT_PATTERN).{0,80}" "$log" | head -n 1))"
            return 2
        fi
        code=$(curl -s -o /dev/null -w '%{http_code}' -m "${HEALTH_CURL_TIMEOUT:-25}" "http://localhost:$port/health" 2>/dev/null)
        if [ "$code" = 200 ]; then
            ok=$((ok + 1))
            [ "$ok" -ge 3 ] && return 0
            sleep "${READY_INTERVAL:-1}"
            continue
        fi
        ok=0
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "  (server process $pid is gone: boot failed)"
            return 1
        fi
        sleep "${BOOT_POLL:-3}"
    done
    echo "  (no readiness within ${BOOT_TIMEOUT:-720} s)"
    return 1
}
