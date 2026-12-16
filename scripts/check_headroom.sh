#!/usr/bin/env bash
# check_headroom.sh [MIN_FREE_MIB] — free device memory per card, from the driver's counters (no GPU compute).
#
# Issue #46: a kernel that loaded after serving started, with 0.40 GiB of device memory free, hung a card. A server
# allocates about 2 GiB of working memory after its graphs are captured (first deep prefill, first sampled request),
# so the boot log's "avail mem" does not show the floor. Run this once the server has served a long request:
#
#   bash scripts/check_headroom.sh          # exit 1 if a card has under 768 MiB free
#
# 768 MiB is about twice the level of the hang. To gain headroom lower the preset's memory fraction (MEM): 0.01 is
# about 350 MiB per card and 7,000 pool tokens on inkling2 at 32 slots.
# Env: MIN_VRAM_MIB (default 16384: skip the iGPU), HEADROOM_SYSFS (default /sys/bus/pci/devices).
set -u
min=${1:-${MIN_FREE_MIB:-768}}
root=${HEADROOM_SYSFS:-/sys/bus/pci/devices}
rc=0; n=0
for d in "$root"/*; do
  [ "$(cat "$d/vendor" 2>/dev/null)" = "0x1002" ] || continue
  [ -r "$d/mem_info_vram_total" ] && [ -r "$d/mem_info_vram_used" ] || continue
  total=$(( $(cat "$d/mem_info_vram_total") / 1048576 ))
  [ "$total" -ge "${MIN_VRAM_MIB:-16384}" ] || continue
  free=$(( total - $(cat "$d/mem_info_vram_used") / 1048576 )); n=$((n + 1))
  if [ "$free" -lt "$min" ]; then
    echo "${d##*/}: $free MiB free of $total: LOW (under $min MiB)"; rc=1
  else
    echo "${d##*/}: $free MiB free of $total: ok"
  fi
done
[ "$n" = 0 ] && { echo "no card with memory counters under $root"; exit 2; }
exit $rc
