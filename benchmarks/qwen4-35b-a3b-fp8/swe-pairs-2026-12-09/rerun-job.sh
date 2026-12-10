#!/usr/bin/env bash
# Qwen4 SWE-bench pairs again for LoopCD with the draft: the first LoopCD-Logits + MTP cell ran on a 179K-token pool and
# re-read whole prompts on 147 turns, so its 16 of 36 against 24 does not separate LoopCD from the cache. Both draft
# cells run here on the same 36 instances at 3 shards with 16 state slots (3 running requests; a pool of about 240K
# tokens with the loop and about 500K without), the chosen draft steps and the chosen checkpoint and eviction flags.
ST=$(head -n 1 ${JOB_STEPS_FILE:-/data/logs/qwen4/mtpsteps/chosen} 2>/dev/null); case "$ST" in 1|2|3) ;; *) ST=3 ;; esac
CA=$(head -n 1 ${JOB_CACHE_ARGS_FILE:-/data/logs/qwen4/cachepress/chosen-args} 2>/dev/null); case "$CA" in --*) ;; *) CA="" ;; esac
if [[ "$CA" =~ --max-mamba-cache-size\ ([0-9]+) ]]; then CA=${CA/--max-mamba-cache-size ${BASH_REMATCH[1]}/--max-mamba-cache-size 16}; else CA="--max-mamba-cache-size 16 $CA"; fi
echo "draft steps $ST | cache flags '$CA'"
SHARDS=3 PAIRS_MTP_STEPS=$ST PAIRS_CACHE_ARGS="$CA" bash ${JOB_PAIRS:-/data/qwen4-work/loopcd/pairs.sh} c t2lgmtpc stockmtpc
echo "LOOPCD PAIRS FAIR DONE"
