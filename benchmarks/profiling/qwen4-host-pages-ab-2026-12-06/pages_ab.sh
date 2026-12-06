#!/usr/bin/env bash
# Qwen4 slow-state A/B (issue #60): PLE host table on reserved hugetlb 2 MiB pages vs default pages. Order H D H D; each
# boot records its first fast-check state (one boot, no retry) and then runs 12 forced KFD eviction rounds. Hugepages are
# reserved before H arms and released before D arms. Writes $L/verdict (hugetlb | default) via pages_verdict.py.
set -u
S=/data/qwen4-work/scripts; L=/data/logs/qwen4/pages-ab; mkdir -p $L
NEED=${HUGEPAGES_NEED:-9850}
log(){ echo "[$(date +%T)] $*" | tee -a $L/summary.log; }
hp(){ sudo -n sysctl -q -w vm.nr_hugepages=$1; sleep 2; awk '/HugePages_Total/{print $2}' /proc/meminfo; }
n=0
for mode in hugetlb default hugetlb default; do
  n=$((n+1)); tag=pages-$mode-$n
  if [ $mode = hugetlb ]; then log "$tag: reserved $(hp $NEED)/$NEED hugepages"; else log "$tag: hugepages released ($(hp 0))"; fi
  REQUIRE_FAST=1 FAST_TRIES=1 FAST_MS=20 SKIP_PROBES=1 EXTRA_PROBES="bash $S/evict_rounds.sh $L/$tag 12" \
    bash $S/boot_probe.sh $tag SGLANG_QWEN4_PLE_HOST_PAGES=$mode
  log "$tag: $(grep -a -c 'PLE table: host pages hugetlb' /data/logs/qwen4/$tag/server.log) hugetlb lines, $(grep -a -c 'MAP_HUGETLB of' /data/logs/qwen4/$tag/server.log) fallbacks; $(grep -a 'fast check' /data/logs/qwen4/$tag/driver.log | tail -1 | cut -c12-) $(grep -a 'BOOT FAIL' /data/logs/qwen4/$tag/driver.log | cut -c1-200)"
  [ -f $L/$tag/rounds.tsv ] && log "$tag rounds (trigger:p50): $(awk 'NR>1{printf "%s:%s ", $2, $5}' $L/$tag/rounds.tsv)"
done
hp 0 > /dev/null
/usr/bin/python3 -I $S/pages_verdict.py $L | tee -a $L/summary.log
