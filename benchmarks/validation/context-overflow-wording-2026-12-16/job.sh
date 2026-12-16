#!/usr/bin/env bash
# Issue 75: the tokenizer manager's context-overflow 400 is worded so that oh-my-pi ends the session instead of
# compacting. Patch 171 (staged, one hunk) appends OpenAI's "maximum context length is N tokens" sentence. This job
# installs it in the serving tree in the queue's own slot (no other job boots meanwhile), checks it with the unit
# test, rolls back on a failure, then boots laguna as shipped and records the 400 a prompt over the context gets.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue75-overflow-wording}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
ST=${JOB_ST:-/data/fleet-work/staged/patch171}; P=$ST/171-context-overflow-openai-wording.patch; LIVE=${JOB_LIVE:-/data/sgl-v100}
T=python/sglang/srt/managers/tokenizer_manager.py; SPY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ -s $P ] && [ -s $ST/test_context_overflow_wording.py ] && [ -s $LIVE/$T ] || { flog "inputs missing"; echo "ISSUE75 INSTALL STOPPED"; exit 4; }
fleet_down
if git -C $LIVE apply --check $P 2>/dev/null; then
  cp $LIVE/$T $FO/tokenizer_manager.py.before
  git -C $LIVE apply $P && flog "patch 171 applied to $LIVE" || { flog "apply failed"; echo "ISSUE75 INSTALL STOPPED"; exit 4; }
elif git -C $LIVE apply -R --check $P 2>/dev/null; then
  flog "patch 171 is already in $LIVE"
else
  flog "patch 171 neither applies nor is applied: tree left as found"; echo "ISSUE75 INSTALL STOPPED"; exit 4
fi
if $SPY -I -m py_compile $LIVE/$T > $FO/compile.log 2>&1 && SGLANG_DIR=$LIVE /usr/bin/python3 -I $ST/test_context_overflow_wording.py > $FO/unit.log 2>&1; then
  flog "compile and unit test pass: $(tail -n 1 $FO/unit.log)"
else
  flog "compile or unit test failed ($(tail -n 1 $FO/compile.log | cut -c1-160) | $(grep -a -m1 -E 'FAILED|Error' $FO/unit.log | cut -c1-160)): rolling back"
  git -C $LIVE apply -R $P && flog "rolled back" || flog "ROLLBACK FAILED: restore $FO/tokenizer_manager.py.before by hand"
  echo "ISSUE75 INSTALL STOPPED"; exit 5
fi
fleet_up laguna overflow-probe; rc=$?
[ $rc = 2 ] && { flog "GPU fault on the probe boot: stopping the job (the patch stays; the unit test passed)"; echo "ISSUE75 INSTALL STOPPED"; exit 2; }
if [ $rc = 0 ]; then
  $PY -I ${JOB_F:-/data/fleet-work}/issue75/overflow_probe.py 23334 $FO/overflow-probe.json $ST > $FO/overflow-probe.log 2>&1; prc=$?
  flog "overflow probe rc=$prc: $(tail -n 1 $FO/overflow-probe.log | cut -c1-700)"
  flog "server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/overflow-probe.server.log), tracebacks $(grep -a -c Traceback $FO/overflow-probe.server.log)"
else
  flog "probe boot failed (rc=$rc); the patch stays, the unit test passed"
fi
fleet_down
echo "ISSUE75 INSTALL DONE"
