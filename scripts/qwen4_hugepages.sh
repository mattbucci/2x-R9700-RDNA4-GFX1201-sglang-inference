#!/usr/bin/env bash
# Reserve or release the 2 MiB huge-page pool for the Qwen4 n-gram table (patch 167, issue #60).
# usage: qwen4_hugepages.sh reserve|release|status   (QWEN4_HUGEPAGES overrides the 9850-page pool, 19.2 GiB)
set -euo pipefail
need=${QWEN4_HUGEPAGES:-9850}
total(){ awk '/HugePages_Total/{print $2}' /proc/meminfo; }
case "${1:-status}" in
  reserve)
    [ "$(total)" -ge "$need" ] || { sudo sh -c 'echo 1 > /proc/sys/vm/compact_memory'; sudo sysctl -q -w vm.nr_hugepages="$need"; }
    [ "$(total)" -ge "$need" ] || { echo "only $(total) of $need huge pages reserved (fragmented memory: stop other servers or reboot)" >&2; exit 1; } ;;
  release) sudo sysctl -q -w vm.nr_hugepages=0 ;;
  status) ;;
  *) echo "usage: $0 reserve|release|status" >&2; exit 2 ;;
esac
grep -E 'HugePages_(Total|Free)' /proc/meminfo
