#!/usr/bin/env bash
# Boot helpers for fleet issue jobs (any preset of scripts/launch.sh on port 23334). Source it with FLEET_OUT set.
#   fleet_pages               release the huge pages the Qwen4 lanes reserve (other presets need that host RAM)
#   fleet_up <preset> <tag> [ENV=VAL ...]   free the cards, boot, wait for readiness; 0 up, 1 boot failed, 2 GPU fault
#                             (launcher options such as "--max-running 3" go in FLEET_LAUNCH_ARGS)
#   fleet_down                free the cards and settle
# A caller stops its sweep on 2 (the card may need scripts/gpu_recover.sh before another boot).
# FLEET_DRY=1 is the CPU dry run: nothing is freed, booted or probed; the commands are printed ($PY becomes an echo).
R=${FLEET_R:-/data/r9700-rebase-v100}; PY=${FLEET_PY:-${FLEET_PY:?server python}}
F=${FLEET_F:-/data/fleet-work}; FO=${FLEET_OUT:?FLEET_OUT}; mkdir -p $FO; export PORT=23334
source $R/scripts/wait-ready.sh
DRY=${FLEET_DRY:-0}; [ "$DRY" = 1 ] && PY="echo DRY python"
flog(){ echo "[$(date +%T)] $*" | tee -a $FO/driver.log; }
fleet_free(){ [ "$DRY" = 1 ] && return 0; bash $R/scripts/free_gpu.sh >/dev/null 2>&1; }
fleet_down(){ [ "$DRY" = 1 ] && { flog "DRY free the cards"; return 0; }; fleet_free; sleep ${FLEET_SETTLE:-30}; }
fleet_pages(){
  [ "$DRY" = 1 ] && { flog "DRY release huge pages (now $(awk '/HugePages_Total/{print $2}' /proc/meminfo))"; return 0; }
  [ "$(awk '/HugePages_Total/{print $2}' /proc/meminfo)" -gt 0 ] && sudo -n sysctl -q -w vm.nr_hugepages=0
  flog "huge pages reserved: $(awk '/HugePages_Total/{print $2}' /proc/meminfo); host memory available $(free -g | awk '/Mem:/{print $7}') GiB"
}
fleet_up(){
  local preset=$1 tag=$2 rc; shift 2
  fleet_down
  flog "boot $tag: $preset ${FLEET_LAUNCH_ARGS:-} $*"
  if [ "$DRY" = 1 ]; then
    (cd $R && env -u MEM -u CTX -u MODEL LAUNCH_DRY_RUN=1 ENV_NAME=sglang-triton36-v100 SGLANG_DIR=/data/sgl-v100 PORT=23334 "$@" bash scripts/launch.sh $preset ${FLEET_LAUNCH_ARGS:-} 2>&1 | tail -n 1 | cut -c1-1200) > $FO/$tag.server.log
    echo $$ > $FO/$tag.pid; flog "DRY launch: $(cut -c1-900 $FO/$tag.server.log)"; return 0
  fi
  # One subshell that execs all the way down (env, setsid, bash, and launch.sh ends in exec), so $! is the server's pid.
  ( cd $R || exit 1
    exec env -u MEM -u CTX -u MODEL ENV_NAME=sglang-triton36-v100 SGLANG_DIR=/data/sgl-v100 PYTHONPATH=${FLEET_PYTHONPATH:-/data/sgl-v100/python} \
     TRITON_CACHE_DIR=/data/cache/triton/cache PORT=23334 "$@" setsid bash scripts/launch.sh $preset ${FLEET_LAUNCH_ARGS:-} > $FO/$tag.server.log 2>&1 < /dev/null ) &
  echo $! > $FO/$tag.pid
  BOOT_TIMEOUT=${FLEET_BOOT_TIMEOUT:-1800} wait_server_ready $FO/$tag.server.log $(cat $FO/$tag.pid) >> $FO/driver.log 2>&1; rc=$?
  if [ $rc != 0 ]; then
    flog "BOOT FAIL $tag rc=$rc: $(grep -a -E 'Error|Traceback|GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log | grep -v 'Ignore import error' | tail -n 3 | cut -c1-240 | tr '\n' '|')"
    return $rc
  fi
  if grep -a -q "post-warmup freeze_gc failed" $FO/$tag.server.log; then flog "freeze_gc re-issued: http $(curl -s -o /dev/null -w '%{http_code}' -m 20 -X POST http://127.0.0.1:23334/freeze_gc)"; fi
  flog "UP $tag: pid $(cat $FO/$tag.pid) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) queues $(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid)/environ 2>/dev/null | grep '^GPU_MAX_HW_QUEUES=')"
  return 0
}
