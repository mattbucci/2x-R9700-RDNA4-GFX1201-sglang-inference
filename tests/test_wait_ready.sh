#!/usr/bin/env bash
# Offline checks for scripts/wait-ready.sh against a stand-in /health endpoint.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_dir/scripts/wait-ready.sh"
work="$(mktemp -d)"
pids=()
cleanup() { for p in "${pids[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; rm -r "$work"; }
trap cleanup EXIT

# serve <name> <status codes...>: answers /health with the codes in order, then repeats the last one.
# Sets PORT; the request count is the size of $work/<name>.hits.
serve() {
    local name=$1; shift
    : > "$work/$name.hits"
    python3 -I - "$work/$name" "$@" <<'PY' &
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
base, codes = sys.argv[1], [int(c) for c in sys.argv[2:]]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        with open(base + ".hits", "a") as f: f.write("x")
        n = len(open(base + ".hits").read())
        self.send_response(codes[min(n, len(codes)) - 1]); self.send_header("Content-Length", "0"); self.end_headers()
s = HTTPServer(("127.0.0.1", 0), H)
open(base + ".port", "w").write(str(s.server_address[1]))
s.serve_forever()
PY
    pids+=($!)
    for _ in $(seq 1 100); do [ -s "$work/$name.port" ] && break; sleep 0.05; done
    PORT=$(cat "$work/$name.port")
}
hits() { wc -c < "$work/$1.hits" | tr -d ' '; }
expect() { # <label> <wanted rc> <got rc>
    [ "$2" = "$3" ] || { echo "FAIL $1: rc $3, wanted $2"; exit 1; }
    echo "ok   $1"
}
export READY_INTERVAL=0.05 BOOT_POLL=0.1 HEALTH_CURL_TIMEOUT=2

# 1. three consecutive 200 answers are needed, one is not enough
serve steady 200
rc=0; wait_server_ready "$work/none.log" || rc=$?
expect "a healthy server is ready" 0 $rc
[ "$(hits steady)" = 3 ] || { echo "FAIL: ready after $(hits steady) answers, wanted 3"; exit 1; }

# 2. an early 200 followed by a 503 does not count toward readiness
serve flap 200 503 200 200 200
rc=0; wait_server_ready "$work/none.log" || rc=$?
expect "a lone 200 before a 503 is not readiness" 0 $rc
[ "$(hits flap)" = 5 ] || { echo "FAIL: ready after $(hits flap) answers, wanted 5"; exit 1; }

# 3. a GPU fault in the log ends the wait at once although the process is alive and silent
serve silent 503
sleep 300 & alive=$!; pids+=($alive)
printf 'boot line\nHW Exception by GPU node-1 (Agent handle: 0x1) reason :GPU Hang\n' > "$work/hang.log"
start=$(date +%s); rc=0; out=$(BOOT_TIMEOUT=60 wait_server_ready "$work/hang.log" $alive) || rc=$?
expect "a GPU hang in the log returns 2" 2 $rc
[ $(( $(date +%s) - start )) -lt 10 ] || { echo "FAIL: the fault took the whole deadline"; exit 1; }
case "$out" in *"HW Exception"*) ;; *) echo "FAIL: the fault line is not reported: $out"; exit 1;; esac

# 4. the fault wins over a server that still answers 200
serve stillup 200
rc=0; wait_server_ready "$work/hang.log" $alive >/dev/null || rc=$?
expect "a fault wins over a 200" 2 $rc
printf 'Memory access fault by GPU node-2\n' > "$work/maf.log"
rc=0; wait_server_ready "$work/maf.log" $alive >/dev/null || rc=$?
expect "a memory access fault returns 2" 2 $rc

# 5. a server process that is gone ends the wait with 1
serve dead 503
true & gone=$!; wait $gone
start=$(date +%s); rc=0; out=$(BOOT_TIMEOUT=60 wait_server_ready "$work/none.log" $gone) || rc=$?
expect "a dead server process returns 1" 1 $rc
[ $(( $(date +%s) - start )) -lt 10 ] || { echo "FAIL: a dead process took the whole deadline"; exit 1; }
case "$out" in *"is gone"*) ;; *) echo "FAIL: no message for the dead process: $out"; exit 1;; esac

# 6. the deadline ends a boot that never answers, and an ordinary traceback is not a GPU fault
printf 'Traceback (most recent call last):\nValueError: bad flag\n' > "$work/tb.log"
start=$(date +%s); rc=0; out=$(BOOT_TIMEOUT=2 wait_server_ready "$work/tb.log" $alive) || rc=$?
expect "the deadline returns 1" 1 $rc
took=$(( $(date +%s) - start )); [ $took -ge 2 ] && [ $took -lt 10 ] || { echo "FAIL: deadline took $took s"; exit 1; }
case "$out" in *"no readiness within 2 s"*) ;; *) echo "FAIL: no deadline message: $out"; exit 1;; esac

echo "wait-ready: all checks passed"
