#!/usr/bin/env bash
# Mistral 5 Nano (issue #82): gate of the Triton linear-attention kernels (SGLANG_GDP_ROCM_KERNELS=triton; the sweep
# reads decode +5.6 % and cold prefill +11 %, one boot, and one of three greedy replies changes) and of a larger
# prefill chunk, on the preset as shipped. The sweep reads cold prefill
# 6 to 8 % faster at 2,048 and 4,096 than at 1,024; a larger chunk needs more transient device memory, and an image
# request beside a full pool leaves about 1 GiB. Per arm: capabilities, needles to 229K, screenshots at 100K / 197K /
# 229K, cache reuse on a 100K prefix, prefill and decode rows, peak device memory sampled every 0.5 s.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/mistral5-nano-chunk-gate}; export FLEET_R=${JOB_R:-/data/fleet-work/promo-snap/m8}
source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
SMP=; trap '[ -n "$SMP" ] && kill $SMP 2>/dev/null; fleet_free' EXIT
W=/data/fleet-work/nemochonk; IMG=$W/work2/img-probes; P=23334; PYV=$HOME/miniforge3/envs/sglang-triton36-v101/bin/python
fleet_pages; mkdir -p $R/benchmarks/quality
for arm in ${JOB_ARMS:-gdp2048:2048:triton c2048:2048:fla gdp1024:1024:triton c1024:1024:fla}; do
  tag=${arm%%:*}; n=${arm#*:}; k=${n#*:}; n=${n%%:*}
  fleet_up nano $tag ENV_NAME=sglang-triton36-v101 SGLANG_DIR=/data/sgl-v101 PYTHONPATH=/data/sgl-v101/python CHUNKED=$n SGLANG_GDP_ROCM_KERNELS=$k; rc=$?
  [ $rc != 0 ] && { flog "$tag no boot rc=$rc"; [ $rc = 2 ] && exit 2; continue; }
  [ "$DRY" = 1 ] && continue
  L=$FO/$tag.server.log
  flog "$tag env: $(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid)/environ | grep -E "^SGLANG_(GDP_ROCM|MISTRAL5_EXPERT|USE_1STAGE|SHORTCUT_ROUTER)" | tr '\n' ' ')"
  flog "$tag chunk: $(grep -a -m1 -oE "'chunked_prefill_size': [0-9]+" $L)"
  ( exec 9>&-; while :; do echo "$(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used)"; sleep 0.5; done > $FO/$tag-vram.tsv ) & SMP=$!
  flog "$tag kernels: $(grep -a -h -oE 'decode-shaped kernel for up to [0-9]+ tokens on|router kernel: on|All-reduce call path: custom' $L | sort | uniq -c | tr '\n' '|')"
  for i in 1 2 3; do (cd $R && $PYV scripts/eval/validate_capabilities.py --port $P --skip-video > $FO/$tag-caps-$i.log 2>&1); flog "$tag caps $i rc=$?: $(grep -a -E 'FAIL|passed' $FO/$tag-caps-$i.log | cut -c1-140 | tr '\n' '|')"; done
  (cd $R && $PYV scripts/eval/deep_greedy_identity.py --port $P --lengths 8192,65536 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1); flog "$tag greedy rc=$?: $(tail -n 2 $FO/$tag-ident.log | cut -c1-120 | tr '\n' '|')"
  (cd $R && $PYV scripts/eval/needle_haystack_probe.py --port $P --tag $tag-needle --lengths 32768,131072,229376 --depths 0.1,0.5,0.9 --flush > $FO/$tag-needle.log 2>&1); rc=$?
  mv -f $R/benchmarks/quality/$tag-needle.json $FO/ 2>/dev/null
  flog "$tag needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-600)"
  for t in 100000 197000 229000; do
    /usr/bin/python3 -I $W/work2/deep_image_probe.py --port $P --image $IMG/ui_1280x800.png --tokens $t --position end --expect "eu-west-3,Quota exceeded" --label $tag --out $FO/$tag-deep-$t.json > $FO/$tag-deep-$t.log 2>&1
    flog "$tag deep image $t rc=$?: $(tail -n 1 $FO/$tag-deep-$t.log | cut -c1-240)"
  done
  (cd $R && $PYV scripts/bench/branch_turn_probe.py --port $P --depth 100000 --turns 4 --arms append:256,branch:256,repeat --label $tag --out $FO/$tag-branch.json > $FO/$tag-branch.log 2>&1); flog "$tag branch-turn rc=$?: $(grep -a 're-reads' $FO/$tag-branch.log | cut -c1-150 | tr '\n' '|')"
  (cd $R && $PYV scripts/bench/decode_ab.py --port $P --contexts 128,32768,221184 --runs 3 --maxtok 80 --label nano-$tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  (cd $R && $PYV scripts/bench/prefill_ttft.py --port $P --contexts 32768,131072,221184 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1); flog "$tag cold prefill rc=$?: $(grep -a 'tok/s' $FO/$tag-ttft.log | cut -c1-90 | tr '\n' '|')"
  flog "$tag log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
  kill $SMP 2>/dev/null; SMP=; flog "$tag $(awk '{if($1>a)a=$1;if($2>b)b=$2} END{printf "peak VRAM %d %d MiB of 32624", a/1048576, b/1048576}' $FO/$tag-vram.tsv)"
  fleet_down
done
echo "NANO CHUNK GATE DONE"
