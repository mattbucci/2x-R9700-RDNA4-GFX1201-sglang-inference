#!/usr/bin/env bash
# Multi-image requests on the nano preset after the one-image-at-a-time vision fix (port 23334).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/mistral5-nano-multi-image}; export FLEET_R=/data/r9700-rebase-v100
source /data/fleet-work/fleet_boot.sh; SMP=; trap '[ -n "$SMP" ] && kill $SMP 2>/dev/null; fleet_free' EXIT
PYV=$HOME/miniforge3/envs/sglang-triton36-v101/bin/python; X=/data/r9700-rebase-v100/experiments/21-mistral5-nano; W=/data/fleet-work/nemochonk/work2
fleet_pages; fleet_up nano fix ENV_NAME=sglang-triton36-v101 SGLANG_DIR=/data/sgl-v101 PYTHONPATH=/data/sgl-v101/python || { flog "no boot"; exit 2; }
[ "$DRY" = 1 ] && exit 0
L=$FO/fix.server.log
( exec 9>&-; while :; do echo "$(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used)"; sleep 0.2; done > $FO/vram.tsv ) & SMP=$!
peak(){ awk '{if($1>a)a=$1;if($2>b)b=$2} END{printf "peak %d %d MiB", a/1048576, b/1048576}' $FO/vram.tsv; }
i=0; for c in "1 1456 0" "5 1456 0" "5 1540 0" "12 1456 0" "20 1540 0" "5 1456 190000" "5 1456 0"; do set -- $c; i=$((i+1))
  o=$($PYV $X/multi_image_probe.py --port 23334 --images $1 --side $2 --text-tokens $3 --seed $i --out $FO/multi-$i.json 2>&1 | tail -n 1 | cut -c1-500)
  flog "text $3: $o | $(peak)"; curl -s -m 25 -o /dev/null http://127.0.0.1:23334/health || { flog "SERVER GONE"; break; }; done
/usr/bin/python3 -I $W/deep_image_probe.py --port 23334 --image $W/img-probes/ui_1280x800.png --tokens 197000 --position end --expect "eu-west-3,Quota exceeded" --out $FO/deep.json > $FO/deep.log 2>&1; flog "deep: $(tail -n1 $FO/deep.log | cut -c1-240) | $(peak)"
(cd $R && $PYV scripts/eval/validate_capabilities.py --port 23334 --skip-video > $FO/caps.log 2>&1); flog "caps: $(grep -a passed $FO/caps.log)"
flog "faults $(grep -a -c -E 'HW Exception|Memory access fault' $L) tracebacks $(grep -a -c Traceback $L) oom $(grep -a -c -i 'out of memory' $L)"
kill $SMP; SMP=; fleet_down; echo DONE
