#!/usr/bin/env bash
# The gemma4 preset (Gemma 4 26B-A4B) points at an AWQ checkpoint that is no longer on disk, so it does not boot as
# shipped here. The local FP8 build (per-channel FP8 weights, per-token FP8 activations, vision tower BF16; the same
# layout as the 31B build that issue #12 moved to) boots through the compressed-tensors override. The preset's context
# is 16,384 (from the torch_native era; the README says the 26B caps near 16-30K). The 12B and 31B Gemma 4 presets
# serve 256K / 131K on the Triton SWA path with patch 175's d512 default.
# Boots at --context-length 16384 / 131072 / 262144, MODEL = the FP8 build: pool and SWA pool lines, VRAM, capabilities
# (text, tools, thinking, image, video), greedy needles reaching the declared context at depth 0.1 / 0.5 / 0.9, cold
# prefill and decode at 128 and at depth, fault / traceback / out-of-memory counts.
# Chunk 1024 on every boot (the last flag wins): chunk 4096 hung a card on the 31B FP8 build (issue #64).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/gemma4-26b-fp8-bringup-c1024}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
vram(){ for d in 0000:03:00.0 0000:07:00.0; do echo -n "$d $(( $(cat /sys/bus/pci/devices/$d/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 )) MiB  "; done; }
P=gemma4; M=${JOB_MODELS:-$HOME/AI/models}/gemma-4-26B-A4B-it-FP8; i=0
for c in ${JOB_ARMS:-16384 131072 262144}; do
  i=$((i+1)); tag=$P-fp8-ctx$c-b$i
  case $c in
    16384) needles=12288; dec=128,12288 ;;
    131072) needles=32768,98304,126976; dec=128,32768,122880 ;;
    *) needles=32768,131072,229376; dec=128,32768,131072,221184 ;;
  esac
  FLEET_LAUNCH_ARGS="--context-length $c --chunked-prefill 1024" fleet_up $P $tag MODEL=$M; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "GEMMA4 26B FP8 BRING-UP STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  L=$FO/$tag.server.log
  flog "$tag served: $(grep -a -m1 -o "'model_path': '[^']*'" $L | sed 's#.*/##') $(grep -a -m1 -o -E "'quantization': '[^']*'" $L) $(grep -a -m1 -o -E "'context_length': [0-9]+" $L) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $L) | $(grep -a -m1 -o -iE 'swa[^,]*tokens[^,]*' $L | cut -c1-120) | VRAM at boot: $(vram)"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
  flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --lengths $needles \
     --depths 0.1,0.5,0.9 --flush > $FO/$tag-needle.log 2>&1; rc=$?; mv -f benchmarks/quality/$tag-needle.json $FO/ 2>/dev/null; exit $rc)
  flog "$tag needle rc=$?: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-500)"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts $dec --runs 3 --maxtok 80 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  flog "$tag VRAM after the deep requests: $(vram)"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i -E 'out of memory|OutOfMemory' $L), refused for length $(grep -a -c -E 'exceeds the maximum allowed length|is longer than the model' $L)"
done
fleet_down
echo "GEMMA4 26B FP8 BRING-UP DONE"
