#!/usr/bin/env bash
# Offline checks for scripts/check_headroom.sh against a stand-in sysfs tree.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
mib=1048576
# card <name> <vendor> <total MiB> <used MiB>
card() { mkdir -p "$work/$1"; echo "$2" > "$work/$1/vendor"; echo $(( $3 * mib )) > "$work/$1/mem_info_vram_total"; echo $(( $4 * mib )) > "$work/$1/mem_info_vram_used"; }
run() { HEADROOM_SYSFS="$work" bash "$repo_dir/scripts/check_headroom.sh" "$@"; }
fail() { echo "FAIL: $*"; exit 1; }

card 0000:03:00.0 0x1002 32624 31639
card 0000:07:00.0 0x1002 32624 31639
card 0000:15:00.0 0x1002 512 205      # iGPU: skipped
card 0000:01:00.0 0x8086 32624 32600  # another vendor: skipped
mkdir -p "$work/0000:00:00.0"         # a device without counters

out=$(run) || fail "985 MiB free on both cards must pass: $out"
[ "$(echo "$out" | wc -l)" = 2 ] || fail "two cards expected: $out"
echo "$out" | grep -q "0000:03:00.0: 985 MiB free of 32624: ok" || fail "free memory line: $out"

card 0000:07:00.0 0x1002 32624 32561
rc=0; out=$(run) || rc=$?
[ "$rc" = 1 ] || fail "63 MiB free must exit 1, got $rc"
echo "$out" | grep -q "0000:07:00.0: 63 MiB free of 32624: LOW (under 768 MiB)" || fail "low line: $out"
echo "$out" | grep -q "0000:03:00.0: 985 MiB free of 32624: ok" || fail "the other card still reads ok: $out"

run 32 > /dev/null || fail "an explicit 32 MiB threshold must pass"
rc=0; MIN_FREE_MIB=2000 run > /dev/null || rc=$?
[ "$rc" = 1 ] || fail "MIN_FREE_MIB=2000 must exit 1, got $rc"

rm -r "$work/0000:03:00.0" "$work/0000:07:00.0"
rc=0; out=$(run) || rc=$?
[ "$rc" = 2 ] || fail "no qualifying card must exit 2, got $rc: $out"
echo "check_headroom: all checks passed"
