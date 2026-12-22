#!/bin/bash
# Unified model launcher for SGLang on 2x R9700 RDNA4
#
# Usage:
#   ./scripts/launch.sh <model> [options]
#   ./scripts/launch.sh devstral
#   ./scripts/launch.sh coder-30b --context-length 16384
#   ./scripts/launch.sh gemma4 --port 8000
#   ./scripts/launch.sh coder-30b --spec --context-length 65536  # ≤64K spec lane (EAGLE3 + split-KV verify)
#   MODEL=/path/to/weights ./scripts/launch.sh coder-next
#
# --spec : enable the validated short/mid-ctx (≤64K) speculative-decode lane for the
#          Coder-30B-A3B family (EAGLE3 draft + split-KV verify kernel). HARD ≤64K guard —
#          spec COLLAPSES at true 256K; no-spec is the 256K path (SPEC_ALLOW_DEEP=1 to force).
#
# Models:
#   devstral       Devstral-24B AWQ (32K context, best all-round)
#   devstral2      Devstral-Small-2 24B FP8 (Mistral3 dense+vision, YaRN 256K, 68% SWE-bench Verified)
#   coder-30b      Qwen3-Coder-30B MoE AWQ (32K, best throughput)
#   coder-next     Qwen3-Coder-Next-80B MoE+DeltaNet AWQ (128K)
#   coder-next-ream Qwen3-Coder-Next REAM 60B AWQ (128K, pruned 80→60B)
#   gemma4         Gemma 4 26B MoE AWQ (4K, GPTQ forced-routing)
#   gemma4-31b     Gemma 4 31B Dense FP8 (local build, vision + video, 131K)
#   gemma4-31b-ct  Gemma 4 31B Dense compressed-tensors (fallback if AWQ breaks quality)
#   qwen35         Qwen3.5-27B DeltaNet AWQ (262K)
#   qwen35-moe     Qwen3.5-35B-A3B MoE+DeltaNet AWQ (REAM/REAP compressed)
#   qwen36-moe     Qwen3.6-35B-A3B MoE+DeltaNet AWQ (thinking+vision, 262K)
#   qwen36-27b     Qwen3.6-27B dense AWQ (thinking+vision, 262K)
#   qwen3vl-32b    Qwen3-VL-32B dense AWQ (thinking+vision, self-recal balanced, 256K)
#   coder-reap-25b Cerebras Qwen3-Coder-REAP-25B-A3B (pruned from Coder-30B, 256K)
#   nemotron-omni  Nemotron-3-Nano-Omni-30B-A3B FP8 (Mamba2 hybrid AVLM+thinking, 256K; triton, patches 046/047)
#   north-mini     Cohere North-Mini-Code-1.0 FP8 (hybrid-SWA MoE, 256K)
#   laguna         Poolside Laguna-XS.2-FP8 (hybrid-SWA MoE coding model, 256K)
#   flint          RecursiveSI Flint FP8 (40B/2.5B-active MoE coder, SWA + learned sinks, 262K; patch 105)
#   nano           Mistral 5 Nano 95B-A7B (hybrid MoE, packed MXFP4 experts, images, 262K; NANO_MTP=1: MTP + images, 143K+ pool)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# What the caller set, before common.sh fills in the defaults: a preset may pin its own tree only when both are unset.
_ENV_ENV_NAME="${ENV_NAME:-}"; _ENV_SGLANG_DIR="${SGLANG_DIR:-}"
# CTX, MEM, CHUNKED, MAX_RUNNING and DECODE_STEPS as the caller set them, before the defaults below overwrite them. The
# _ENV_ names are accepted as well (older callers use them).
for _knob in CTX MEM CHUNKED MAX_RUNNING DECODE_STEPS; do
    _captured="_ENV_$_knob"
    printf -v "$_captured" '%s' "${!_captured:-${!_knob:-}}"
done
unset _knob _captured
source "$SCRIPT_DIR/common.sh"

# --- Defaults (overridden by model preset, then by CLI flags) ---
MODEL="${MODEL:-}"
TOKENIZER=""
# ⚠ This pins QUANT=awq NOW, before the preset case runs — so a preset CANNOT set a
# non-awq default via QUANT="${QUANT:-moe_wna16}" (the :- no-ops, QUANT is already "awq").
# Presets that need a non-awq default MUST hard-set (QUANT="moe_wna16"). Env override still
# works either way. (This trap silently shipped awq → OOM for coder-next and the since-removed glm45-air; 2026-06-17.)
QUANT="${QUANT:-awq}"
DTYPE="float16"
CTX=32768
_ENV_KV_DTYPE="${KV_DTYPE:-}"
KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e4m3}"
MEM=0.85
MAX_RUNNING=32
CHUNKED=4096
DECODE_STEPS=4
CUDA_GRAPH="--disable-decode-cuda-graph --disable-prefill-cuda-graph"; [[ "${CUDA_GRAPH_ENABLE:-}" == "1" ]] && CUDA_GRAPH=""  # default off; CUDA_GRAPH_ENABLE=1 turns graphs on (overridden off again by DeltaNet/mamba presets below)
MAMBA_CACHE=""
CHAT_TEMPLATE=""
REASONING=""
TOOL_CALL_PARSER=""
ATTN_BACKEND="${ATTN_BACKEND:-triton}"
FP8_GEMM_BACKEND="${FP8_GEMM_BACKEND:-}"
OVERLAP="--disable-overlap-schedule"
WARMUP=""
WATCHDOG=600
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_ENV="${EXTRA_ENV:-}"
SGLANG_SECURE_LAUNCH="${SGLANG_SECURE_LAUNCH:-0}"
SGLANG_TRUST_REMOTE_CODE="${SGLANG_TRUST_REMOTE_CODE:-1}"
SGLANG_ENABLE_METRICS="${SGLANG_ENABLE_METRICS:-1}"
MAX_QUEUED_REQUESTS="${SGLANG_MAX_QUEUED_REQUESTS:-}"
CUSTOM_AR="--disable-custom-all-reduce"
[[ "${ENABLE_CUSTOM_ALL_REDUCE:-}" == "1" ]] && CUSTOM_AR=""
# Tensor-parallel size defaults to the selected GPUs (both R9700s by default).
# EAGLE3/spec-decode on moe_wna16 MoE targets runs best at TP2 — BUT only with
# `--speculative-attention-mode decode` in EXTRA_ARGS; without it the default
# `prefill` mode DEADLOCKS at TP2 (boots, then zero forward progress). With
# decode-mode, TP2+EAGLE3 reaches full 256K @ ~97 tok/s. See README "Spec-decode
# coverage map" Coder-30B row for the exact recipe.
configure_gpu_selection 0,1

# --- Model presets ---
apply_preset() {
    case "$1" in
        devstral)
            # Long-context target: 131K.  At this context, KV cache (~65 GB at
            # FP8 for 131K) fills most VRAM even with MAX_RUNNING=8.  For multi-
            # user at 32K throughput, use: --context-length 32768 --max-running 64
            MODEL="${MODEL:-$MODELS_DIR/Devstral-24B-AWQ-4bit-calibrated}"
            CTX=131072; MEM=0.90; MAX_RUNNING=8; CHUNKED=8192
            TOOL_CALL_PARSER="mistral"
            OVERLAP=""
            ;;
        devstral2)
            # Devstral Small 2 (2512) — Mistral3, dense 24B + vision tower, YaRN
            # rope (text_config.rope_parameters; max_position 393216, recommended
            # max_seq_len 262144 = 256K). OFFICIAL Mistral FP8 — Mistral ships this
            # model FP8-only (no BF16 upstream; both HF model-* and the Mistral-native
            # consolidated-* are FP8). quant_method=fp8, activation_scheme=static,
            # per-tensor (weight_block_size=null); vision_tower + multi_modal_projector
            # + lm_head kept BF16 via modules_to_not_convert. So we serve their
            # first-party FP8 via --quantization fp8 (NOT compressed-tensors — forcing CT
            # builds the wrong param types and crashes the loader). NOTE the scale-name
            # quirk: Mistral uses weight_scale_inv/activation_scale; if SGLang's mistral.py
            # doesn't remap these (it only handles the older .qscale_act), patch the remap.
            # 68% SWE-bench Verified base. Clean chat template (bos via {{ bos_token }}
            # variable, no Devstral-1 BOS <unk> bug). New Mistral tool format
            # [TOOL_CALLS]name[ARGS]args → mistral parser (verified: emits valid tool_calls).
            # FP8 is NATIVE here (not upcast): params FP8 11.11 GB + BF16 1.82 GB =
            # 12.93 GB/card; decode uses native FP8 GEMMs (rocBLAS F8BS). patches/042
            # reclaims per-tensor-FP8 loading transients (synchronize + gc.collect x2 +
            # empty_cache before KV-pool sizing). BUT max single-sequence context is
            # ~180K, NOT 256K (re-measured 2026-05-31 post-iommu=pt: max_total_num_tokens
            # = 180572 @mem0.90, 164978 @mem0.92 — raising mem-fraction does NOT help;
            # only ~12.5 GB free at KV sizing). The earlier "126K→413K → full 256K" claim
            # does NOT hold for THIS v2-with-vision build (the BF16 vision tower + residual
            # transients eat the KV budget; that figure was likely the v1 text-only
            # Devstral-Small-2507).
            # RESOLVED 2026-05-31: the FP8 ~180K cap is WEIGHT-SIZE bound, not a
            # reclaimable transient — patch-042 underdelivers for the VL build because
            # the FP8 weights (~12.9 GB/card) + BF16 vision tower simply leave <13 GB
            # for KV. AWQ-int4 (~½ the weight bytes) is the dense-VL 256K path: it boots
            # with max_total_num_tokens=507683 (full 262144 KV) at mem 0.92, basic+vision
            # +tool-call PASS, 241K-tok needle PASS. So devstral2 now DEFAULTS TO AWQ.
            # FP8 dir still serves via `QUANT=fp8 MODEL=<fp8-dir> launch.sh devstral2`
            # (caps ~180K). Built from the official FP8 via dequant_fp8_to_bf16.py ->
            # code+vision AWQ calibration; vision_tower/multi_modal_projector/lm_head BF16.
            MODEL="${MODEL:-$MODELS_DIR/Devstral-Small-2-24B-AWQ}"
            # Ensure the agentic sampling defaults (see note below) live in the model's
            # generation_config.json so SGLang's --sampling-defaults model applies them
            # (opencode omits temperature/repetition_penalty, so the server fills them in).
            # Idempotent: only writes when the values differ. set DEVSTRAL2_TEMP to override.
            python3 - "$MODEL" "${DEVSTRAL2_TEMP:-0.5}" <<'PYEOF' 2>/dev/null || true
import json, os, sys
p = os.path.join(sys.argv[1], "generation_config.json")
temp = float(sys.argv[2])
try:
    d = json.load(open(p))
    if d.get("temperature") != temp or d.get("repetition_penalty") != 1.1:
        d["temperature"] = temp; d["repetition_penalty"] = 1.1; d["do_sample"] = True
        json.dump(d, open(p, "w"), indent=2)
        print(f"  [devstral2] sampling defaults set: temperature={temp}, repetition_penalty=1.1")
except Exception as e:
    print(f"  [devstral2] WARN: could not set sampling defaults in {p}: {e}")
PYEOF
            CTX=262144; MEM="${MEM:-0.92}"; MAX_RUNNING=8; CHUNKED=8192
            DTYPE="bfloat16"; QUANT="${QUANT:-awq}"
            TOOL_CALL_PARSER="mistral"
            # Patched template drops the upstream alternation guard that mis-counts tool
            # turns → "roles must alternate" 400 on opencode rollouts.
            #
            # AGENTIC RELIABILITY (root-caused + fixed 2026-05-31, replaces the earlier
            # "intermittent, unfixable" reading — that was WRONG; SGLang tool parsing is
            # correct, proven by 179/179 valid calls + streaming unit tests). Two real
            # failure modes, both now addressed:
            #   1. In-context repetition-loop lock-in at the model's recommended temp 0.15
            #      (e.g. django-10914: 412 identical glob calls → timeout-empty). Penalties
            #      can't escape a locked loop; only a higher temperature avoids lock-in.
            #      FIX: generation_config.json temperature 0.15→0.5 + repetition_penalty 1.1
            #      (applied server-side via --sampling-defaults model, which SGLang fills in
            #      because opencode omits both — no opencode/CLI change needed). django went
            #      412-glob-loop → RESOLVED with this.
            #   2. [TOOL_CALLS]-omission: the model intermittently emits `name[ARGS]{json}`
            #      WITHOUT the leading [TOOL_CALLS] token (more often at higher temp), so the
            #      whole call leaked as assistant text and opencode ended the episode empty.
            #      FIX: patches/040-devstral-toolcall-omission-recovery.patch teaches
            #      MistralDetector to anchor on [ARGS] (+ hold a trailing known tool name in
            #      streaming, since SGLang streams the name token before [ARGS]). seaborn went
            #      task-omission-empty → RESOLVED; requests empty → 1953B. Single-token tools
            #      (glob/read/grep/bash/edit/write/task) covered by patch 040; multi-token
            #      names (todowrite/webfetch) now covered by patch 056 (2026-06-15) — the
            #      streaming name hold-back matches a trailing PREFIX of a known tool, not
            #      just an exact name, so a name split across stream chunks (todo+write)
            #      stays intact until [ARGS] arrives. Unit-tested (multi+single+canonical
            #      recover; prose with tool-name-prefix words preserved, no drops).
            # Net on the curated 6-subset: 2/6 resolved (django+seaborn) + 4/6 non-empty at
            # timeout 300 (vs baseline ~loops/empties). Remaining empties are model capability
            # (explains-instead-of-edits), not SGLang. mistral_common path stays a dead-end
            # here (pixtral add_special_tokens crash → 1-token EOS on this multimodal Mistral3).
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/devstral2_chat_template.jinja"
            OVERLAP=""
            # Patch 108 fp8 QK dot in extend attention (gate 2026-11-02, same session, default first): cold prefill
            # 47.0 -> 31.2 s at 58K and 394 -> 188 s at 197K (-34 % / -52 %), 7.3K unchanged; no split-KV route on this preset, so the
            # 1-token cache-hit turn also drops 539 -> 272 ms at 52K and 954 -> 438 ms at 104K; natural needle 6/6 and 256K reasoning
            # probe identical cell by cell on both arms, text + vision probes equal. EXTEND_FP8_QK=0 restores the upcast.
            export SGLANG_EXTEND_FP8_QK="${EXTEND_FP8_QK:-1}"
            ;;
        coder-30b)
            # 2026-05-28 — default points at *-AWQ-native (the 16 GB native-AWQ
            # moe_wna16 checkpoint, quant_method=awq). The plain `Qwen3-Coder-30B-A3B-AWQ`
            # dir is a COMPLETE 16 GB model but in compressed-tensors format
            # (quant_method=compressed-tensors) → forcing --quantization moe_wna16 on it
            # crashes in compressed_tensors_wNa16.process_weights_after_loading. Native AWQ
            # is also ~6x faster than the CT kernel on ROCm, so it's the right default.
            # TODO(naming): per HF convention native should live at `-AWQ` and CT at
            # `-AWQ-CT`; the two dirs are currently swapped/mislabeled. Rename via HF
            # move_repo (user's domain — involves the mattbucci/ repos), don't blind-move.
            MODEL="${MODEL:-$MODELS_DIR/Qwen3-Coder-30B-A3B-AWQ-native}"
            # Env-overridable defaults — coder-30b is 30B AWQ MoE; default
            # ctx=32K + max_running=32 doesn't fit on TP=1 / 24 GB cards.
            # Override via `CTX=2048 MEM=0.92 MAX_RUNNING=1 launch.sh coder-30b`
            # for tighter test envs (sweep validation, single-card).
            # 2026-05-08 — DTYPE=bfloat16 + QUANT=moe_wna16. Sister Qwen3MoE
            # presets (qwen35-moe, coder-reap-25b, qwen36-moe) all run on
            # moe_wna16 + bf16 cleanly. coder-30b case was missing both
            # overrides and inherited fp16 + plain `awq` from line 35/34
            # globals — that path routes 128 experts × 48 layers × 3 projs
            # through per-Linear AWQ kernels per forward, triggering HSAIL
            # 0x1016 on first inference. moe_wna16 fuses the experts.
            QUANT="moe_wna16"
            DTYPE="bfloat16"
            CTX="${_ENV_CTX:-32768}"
            MAX_RUNNING="${_ENV_MAX_RUNNING:-32}"
            CHUNKED="${_ENV_CHUNKED:-4096}"
            DECODE_STEPS="${_ENV_DECODE_STEPS:-8}"
            MEM="${_ENV_MEM:-$MEM}"
            TOOL_CALL_PARSER="qwen3_coder"
            # cuda-graph ON: pure-attention A3B MoE decode is DISPATCH-bound at M=1
            # (~52% of TPOT is launch gap — 40.6ms wall vs 19.5ms GPU-busy at ctx8K),
            # so graph capture ~2.3x's single-user decode (24.7 → 57.6 tok/s @short,
            # 23.3 @128K; coherent; capture 0.39 GB). Opposite of the GPU-bound dense
            # models where cuda-graph gives no help. No DeltaNet/mamba state here.
            CUDA_GRAPH=""
            ;;
        coder-next)
            # Long-context target: 131K by default (can push to 256K with CLI
            # --context-length 262144 once VRAM headroom confirmed).  MoE + DeltaNet
            # hybrid, BF16 DeltaNet/attention = ~23 GB/GPU, small window for KV.
            # 2026-05-11 — QUANT="moe_wna16" + DTYPE="bfloat16" required (same
            # rule as coder-30b/qwen35-moe/qwen36-moe). AWQConfig.get_quant_method
            # returns None for FusedMoE on non-NPU; default `awq`+`fp16` allocates
            # experts as BF16 (768 MiB × num_layers) → OOM at model-load time.
            # Surfaced via Phase 3 ship validation.
            MODEL="${MODEL:-$MODELS_DIR/Qwen3-Coder-Next-AWQ}"
            # Hard-set (NOT ${QUANT:-...}): the override-default no-ops because the global
            # default at line ~36 already pins QUANT=awq before this case runs — so the
            # documented "default awq+fp16 → experts BF16 → OOM" failure above is exactly
            # what shipped. moe_wna16 is required, same as coder-30b/gemma4 (which hard-set
            # it). Env override still works (QUANT=auto-round propagates through line 36).
            # (Latent since written; caught 2026-06-17 alongside the same trap on the since-removed glm45-air preset.)
            QUANT="moe_wna16"
            DTYPE="bfloat16"
            CTX=131072; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=32; MEM=0.85
            MAMBA_CACHE="--max-mamba-cache-size 8"
            TOOL_CALL_PARSER="qwen3_coder"
            WATCHDOG=1800
            ;;
        coder-next-ream)
            # Long-context target: single-user 256K.  Drop MAX_RUNNING to 8 so
            # KV cache can stretch to full context without batched-request
            # contention.  BF16 DeltaNet/attention weights already dominate
            # per-GPU VRAM (~23 GB); KV cache at FP8 adds ~8 KB/token.
            # 2026-05-11 — QUANT="moe_wna16" + DTYPE="bfloat16" required (same
            # rule as coder-next above). Validation sweep confirmed default
            # `awq`+`fp16` causes unquant.py expert allocation → OOM.
            MODEL="${MODEL:-$MODELS_DIR/Qwen3-Coder-Next-REAM-AWQ}"
            QUANT="moe_wna16"
            DTYPE="bfloat16"
            CTX=131072; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=24; MEM=0.85
            MAMBA_CACHE="--max-mamba-cache-size 8"
            TOOL_CALL_PARSER="qwen3_coder"
            WATCHDOG=1800
            # M=1 decode is launch/dispatch-bound (DeltaNet+MoE, same class as
            # qwen35/36-moe) — the cuda-graph-OFF curve is flat ~21 tok/s. Graph
            # capture (bit-exact for DeltaNet+MoE) gives ~2.1x at short/mid ctx;
            # at 131K the win flattens to ~1.07x as this 60B's real per-token
            # compute (~45 ms) meets the launch-overhead ceiling — no regression.
            CUDA_GRAPH=""
            ;;
        gemma4)
            # Local FP8 build from the upstream BF16 (per-channel FP8 weights, per-token FP8 activations, vision tower
            # BF16; the same layout as gemma4-31b). The compressed-tensors config.json switches QUANT below.
            # MODEL=.../gemma-4-26B-A4B-it-AWQ-GPTQ-v2-fixed serves the earlier AWQ build with QUANT=moe_wna16
            # (AWQConfig.get_quant_method returns None for FusedMoE, which leaves the experts at random init).
            MODEL="${MODEL:-$MODELS_DIR/gemma-4-26B-A4B-it-FP8}"
            # BF16 dir is reference-only; fall back to the AWQ dir's bundled
            # tokenizer when it's absent (preset crashloops otherwise).
            # Prefer the BF16 dir's tokenizer, but only if it actually has one — the
            # dir can exist as an empty/symlink placeholder (FP8 builds carry their own
            # tokenizer), so test for tokenizer.json, not mere dir existence.
            GEMMA_TOK="$MODELS_DIR/gemma-4-26B-A4B-it-BF16"; [ -f "$GEMMA_TOK/tokenizer.json" ] || GEMMA_TOK="$MODEL"
            TOKENIZER="--tokenizer-path $GEMMA_TOK"
            QUANT="moe_wna16"
            DTYPE="bfloat16"
            # TRITON flash attention (memory-efficient; SWA path comes from patch 001).
            # Validated long-context unblock: gemma-4-26B serves a 110K-tok prefill on
            # triton (no OOM, ~16.5 tok/s, image+thinking preserved), whereas torch_native
            # (ROCm has only the MATH SDPA backend -> O(chunk x ctx) score materialization)
            # OOMs the global-attention layers past ~32-64K. Override ATTN_BACKEND=torch_native
            # for the old fallback (correct but caps long context).
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"
            REASONING="--reasoning-parser gemma4"
            TOOL_CALL_PARSER="gemma4"
            # R9700 FIX (2026-05-31): patched chat template closes assistant tool-call
            # turns with <turn|>(106). The model-dir template left a tool-call turn
            # UNCLOSED when followed by a user turn (e.g. opencode's title-gen), so the
            # model never emitted the stop token -> ran to max_new_tokens (8192) ->
            # opencode hung -> empty diff / fleet timeout. Fixes gemma4 + gemma4-31b.
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/gemma4_chat_template.jinja"
            # Context 262,144 on the FP8 build: needles 9/9 to 229K, caps 5/5, about 29 GiB per card after the deep
            # requests. Chunk 1024 as on gemma4-31b (4096 hung a card in a 32K prefill there, issue #64).
            CTX=262144; MAX_RUNNING=8; CHUNKED=1024
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            OVERLAP=""
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --swa-full-tokens-ratio 0.0625"  # 3090 Track A: SWA sub-pool default 0.8 wastes KV; ratio floor=window+chunk (UNVALIDATED here)
            # cuda-graph ON: pure-attention MoE (sliding+full), dispatch-bound M=1 decode
            # → cuda-graph 1.67x (31.9 → 53.2 tok/s short). Triton SWA flash captures fine;
            # validate_capabilities 3/3 PASS under graph (basic+thinking+VISION intact).
            CUDA_GRAPH=""
            ;;
        gemma4-31b)
            # Local FP8 build from the upstream BF16 (scripts/quantize/quantize_fp8_manual.py: per-channel FP8
            # weights, per-token FP8 activations; vision tower, routers and lm_head stay BF16). Text, tools, thinking,
            # image and video pass (issue #12: the earlier in-house AWQ build had no vision tower).
            # MODEL=.../gemma-4-31B-AWQ serves an AWQ build; a compressed-tensors config.json switches QUANT below.
            MODEL="${MODEL:-$MODELS_DIR/gemma-4-31b-it-FP8}"
            QUANT="${G4_31B_QUANT-awq}"
            DTYPE="bfloat16"
            # TRITON default (same Gemma4 SWA path as gemma4-26b via patch 001). The
            # old "~105K @mem0.92, weight-bound" reading was WRONG — it was SWA-pool-
            # bound: with --swa-full-tokens-ratio 0.0625 (below) the KV pool jumps to
            # 570K-tok at full context_len=262144 (2026-06-14), so the dense 31B
            # reaches full 256K in AWQ. Coherent + needle PASS at long ctx.
            # torch_native fallback caps ~32-64K. Override ATTN_BACKEND=torch_native.
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"
            REASONING="--reasoning-parser gemma4"
            TOOL_CALL_PARSER="gemma4"
            # R9700 FIX (2026-05-31): same unclosed-tool-call-turn template bug as
            # gemma4 (identical chat template) — runaway gen on multi-turn tool history.
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/gemma4_chat_template.jinja"
            # Chunk 1024 kept (issue #18): 2048 gains 2-3 %, 4096 hangs a card in the first 32K prefill (issue #64).
            CTX=131072; MEM=0.92; MAX_RUNNING=8; CHUNKED=1024
            # Extend tile 16,16,4 at head dim 512 (the global layers; patch 175, issue #18, four boots on the FP8 build):
            # cold prefill 90.5 -> 64.0 s at 58.7K tokens and 335.9 -> 217.1 s at 124.8K, a turn of 8,192 tokens behind
            # 117K 20.0 -> 12.4 s, decode unchanged. Needles 32K-124K x 3 depths 9/9 per boot, the 125K two-needle probe
            # 7/7 per boot (greedy, 2 cold + 4 cached at T=1.0), caps 5/5; greedy text can differ (the reduction order
            # changes). EXTEND_TILE_BY_DIM= (empty) falls back to the gfx120x default 16,64,4 (bit-identical to 64,64,4).
            export SGLANG_EXTEND_TILE_BY_DIM="${EXTEND_TILE_BY_DIM-512:16,16,4}"
            # Gemma hybrid-SWA KV economics (3090 hand-off): default 0.8x SWA sub-pool
            # wastes KV since sliding layers (50/60, window=1024) only attend `window`
            # tokens. Floor 0.0625*ctx >> window+chunk. Matches the gemma4-26b preset
            # + 3090's validated value; frees KV beside the dense-31B weights.
            EXTRA_ARGS="${EXTRA_ARGS:-} --swa-full-tokens-ratio 0.0625"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            # CUDA graphs on (issue #50): dense AWQ decode 27.0 -> 33-35 tok/s at 1K-29K, needle 9/9 to 103K, a
            # 2,560-token generation clean. CUDA_GRAPH_ENABLE=0 does not turn them off; use EXTRA_ARGS.
            CUDA_GRAPH=""
            OVERLAP=""
            ;;
        gemma4-12b)
            # gemma4-12b: in-house AWQ (mattbucci/gemma-4-12B-AWQ). Dense Gemma 4 12B —
            # same triton SWA path + gemma4 reasoning/tool/chat-template family as gemma4-31b
            # (reasons in `content`, not a <think> channel — see README CoT-elicit note).
            # Smallest dense Gemma => most KV headroom: 3090 measured a 565K-tok pool at full
            # ctx via --swa-full-tokens-ratio 0.0625, so it reaches full 256K comfortably.
            # gfx1201 native e4m3 FP8 KV (no e5m2 needed, unlike the 3090's triton-forced path).
            MODEL="${MODEL:-$MODELS_DIR/gemma-4-12B-AWQ}"
            # G4_12B_QUANT= (empty) serves an unquantized checkpoint (MODEL=.../gemma-4-12B-it-BF16), as on gemma4-31b.
            QUANT="${G4_12B_QUANT-awq}"
            DTYPE="bfloat16"
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"   # torch_native fallback caps ~32-64K
            REASONING="--reasoning-parser gemma4"
            TOOL_CALL_PARSER="gemma4"
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/gemma4_chat_template.jinja"
            # Chunk 8192 (issue #18, six boots): cold prefill 44.8 -> 40.6 s at 58.7K tokens and 309 -> 295 s at 176K, a
            # turn of 8,192 new tokens behind 176K 15.1 -> 14.6 s; decode, the KV pool and capabilities unchanged.
            CTX=262144; MEM=0.92; MAX_RUNNING=8; CHUNKED=8192
            # Extend tile 16,16,4 at head dim 512 (the global layers; patch 175, issue #18, eight boots): cold prefill
            # 41.0 -> 25.8 s at 58.7K tokens, 299 -> 156.5 s at 176K, 402 -> 252 s at 224K, a turn of 8,192 tokens
            # behind 176K 14.9 -> 7.1 s. Needles 32K-224K x 3 depths, the 176K two-needle probe greedy and 12 samples
            # at T=1.0, caps 5/5: all pass in both arms; greedy text can differ (the reduction order changes).
            # EXTEND_TILE_BY_DIM= (empty) falls back to the gfx120x default 16,64,4 (bit-identical to 64,64,4).
            export SGLANG_EXTEND_TILE_BY_DIM="${EXTEND_TILE_BY_DIM-512:16,16,4}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --swa-full-tokens-ratio 0.0625"  # Gemma hybrid-SWA KV floor (see gemma4-31b)
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            # CUDA graphs on (issue #53): one request 33.5 / 33.2 / 33.0 -> 65.5 / 62.5 / 61.2 tok/s at 26 / 7.4K / 29K input
            # tokens and 33.3 -> 50.9 at 257K, 2 / 4 / 8 requests 40 / 80 / 157 -> 42 / 84 / 164; greedy text and the
            # needle grid identical to eager, caps 5/5. Graphs for batch sizes 1, 2, 4, 8 take 0.98 GB per card.
            # DISABLE_CUDA_GRAPH=1 turns them off.
            CUDA_GRAPH=""
            OVERLAP=""
            ;;
        gemma4-31b-autoround)
            # Legacy AutoRound-derived ship (mattbucci/gemma-4-31B-it-AutoRound-AWQ).
            # 50.4% negative scales (non-standard); vision returns wrong-but-short
            # answer ("cuneiform character") instead of crashing. Kept for users
            # who need vision-doesn't-crash even at the cost of vision-correctness.
            # Superseded by `gemma4-31b` for basic + thinking workloads.
            MODEL="${MODEL:-$MODELS_DIR/gemma-4-31B-it-AutoRound-AWQ}"
            TOKENIZER="--tokenizer-path $MODELS_DIR/gemma-4-31B-it-BF16"
            QUANT="awq"
            DTYPE="bfloat16"
            ATTN_BACKEND="torch_native"
            REASONING="--reasoning-parser gemma4"
            TOOL_CALL_PARSER="gemma4"
            CTX=8192; MAX_RUNNING=8; CHUNKED=4096
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            OVERLAP=""
            ;;
        gemma4-31b-ct)
            # Compressed-tensors fallback: no CT→AWQ conversion, loads GPTQ directly
            MODEL="${MODEL:-$MODELS_DIR/gemma-4-31B-it-CT-GPTQ-128g}"
            TOKENIZER="--tokenizer-path $MODELS_DIR/gemma-4-31B-it-BF16"
            QUANT="compressed-tensors"
            DTYPE="bfloat16"
            REASONING="--reasoning-parser gemma4"
            TOOL_CALL_PARSER="gemma4"
            CTX=8192; MAX_RUNNING=8; CHUNKED=4096
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            OVERLAP=""
            ;;
        qwen35-moe)
            # Long-context target: single-user 256K. Our own REAP-pruned (35B-A3B
            # -> 28B-A3B) + native-AWQ build: MoE experts AWQ-int4, attn + shared +
            # DeltaNet stay BF16, leaving ample KV headroom; FP8 KV gives 256K+ for
            # single user. (2026-05-31: repointed from the never-built
            # Qwen3.5-35B-A3B-GPTQ-Int4 path that caused the fleet SERVE_FAILED
            # OSError to the on-disk Qwen3.5-28B-A3B-REAP-AWQ.)
            MODEL="${MODEL:-$MODELS_DIR/Qwen3.5-28B-A3B-REAP-AWQ}"
            QUANT="moe_wna16"
            DTYPE="bfloat16"
            CTX=262144; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=8; MEM=0.85
            MAMBA_CACHE="--max-mamba-cache-size 8"
            # R97-R (2026-11-01, user decision): hybrid radix cache on extra_buffer (64-token Mamba state grid, overlap on)
            # so agentic turns hit the cached state at the exact prompt end — see the qwen38 block. Gates on this preset
            # (benchmarks/profiling/hybrid-cache-extra-buffer-fleet-2026-11-01.md): 1-token agentic turn 1.3 / 1.1 / 3.9 s -> 0.10 / 0.47 / 0.92 s at 6.5K / 52K / 104K cached;
            # single-message needle grid identical; across-turn cells shuffle through the thinking cap on both arms.
            # MAMBA_CACHE_STRATEGY=no_buffer restores the old behaviour.
            EXTRA_ARGS="${EXTRA_ARGS:-} --mamba-radix-cache-strategy ${MAMBA_CACHE_STRATEGY:-extra_buffer}"
            [[ "${MAMBA_CACHE_STRATEGY:-extra_buffer}" == "no_buffer" ]] && EXTRA_ARGS="$EXTRA_ARGS --disable-overlap-schedule"
            # Patch 110 (2026-11-02 gate): cache-hit extends of <= 256 new tokens through the split-KV verify kernel in
            # 64-row chunks. Warmed agentic turns 1 / 64 / 256 new tokens 410 / 338 / 285 -> 76 / 102 / 130 ms at 52K and 805 / 514 / 454 -> 72 / 103 / 155 ms at 104K cached; needle across a turn equal
            # (every miss is a finish=length thinking-cap cell on both arms), caps 5/5. EXTEND_SPLITKV_MAX=0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${EXTEND_SPLITKV_MAX:-256}"
            REASONING="--reasoning-parser qwen3"
            TOOL_CALL_PARSER="qwen3_coder"
            WARMUP="--skip-server-warmup"
            OVERLAP=""
            # cuda-graph ON: DeltaNet+MoE M=1 decode is dispatch-bound like the
            # pure-attention MoE → ~2.3-2.5x decode. Recurrent-state capture is
            # numerically EXACT (qwen36-moe ON-vs-OFF temp-0 diff = bit-identical,
            # similarity 1.000; 3/3 capabilities incl. thinking+vision under graph).
            CUDA_GRAPH=""
            ;;
        qwen36-moe)
            # Qwen3.6-35B-A3B (2026-04-18).  Same architecture as Qwen3.5-35B
            # (Qwen3_5MoeForConditionalGeneration class) but thinking-enabled by
            # default + native multimodal.  BF16 weights are 67 GB — MUST be
            # calibrated first or it won't fit (60 GB total VRAM).  Default
            # path points at our thinking+vision-calibrated compressed-tensors
            # output.  No official GPTQ from Qwen as of 2026-04-18.
            # Default path: native AWQ (moe_wna16) converted from CT via
            # scripts/quantize/convert_moe_ct_to_awq.py.  On RDNA4 this ran
            # 6x faster than the compressed-tensors kernel (21.6 vs 3.6 tok/s).
            # 2026-05-27: default → 3090-recal mattbucci/Qwen3.6-35B-A3B-AWQ
            # (validated on RDNA4 256K: basic+thinking+vision PASS). Old
            # -native-thinking-vision dir kept as fallback.
            MODEL="${MODEL:-$MODELS_DIR/Qwen3.6-35B-A3B-AWQ}"
            [[ -d "$MODEL" ]] || MODEL="$MODELS_DIR/Qwen3.6-35B-A3B-AWQ-native-thinking-vision"
            # pi/little-coder sends a `developer` role the stock Qwen3.6 template rejects
            # ("Unexpected message role" -> SGLang 400 -> empty 2s rollout); remap dev->system.
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/qwen3.6_devrole_chat_template.jinja"
            # Auto-detect quant format: CT ships compressed-tensors, our
            # native AWQ and palmfuture's GPTQ-Int4 both ship moe_wna16.
            if [[ -f "$MODEL/config.json" ]] && \
               grep -q '"quant_method": *"compressed-tensors"' "$MODEL/config.json" 2>/dev/null; then
                QUANT="compressed-tensors"
            else
                QUANT="moe_wna16"
            fi
            DTYPE="bfloat16"
            CTX=262144; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=8; MEM=0.85
            MAMBA_CACHE="--max-mamba-cache-size 8"
            # R97-R (2026-11-01): hybrid radix cache on extra_buffer (64-token Mamba state grid, overlap on) — see the
            # qwen38 block. Gates on this preset: 1-token agentic turn 1.10 / 1.05 / 3.89 s -> 0.10 / 0.47 / 0.90 s at
            # 6.5K / 52K / 104K cached, needle 6/6 single-message and 5/6 -> 6/6 across a turn boundary, caps 5/5,
            # pool unchanged. MAMBA_CACHE_STRATEGY=no_buffer restores the old behaviour.
            EXTRA_ARGS="${EXTRA_ARGS:-} --mamba-radix-cache-strategy ${MAMBA_CACHE_STRATEGY:-extra_buffer}"
            [[ "${MAMBA_CACHE_STRATEGY:-extra_buffer}" == "no_buffer" ]] && EXTRA_ARGS="$EXTRA_ARGS --disable-overlap-schedule"
            # QWEN36_MTP_STEPS=1|2|3 (issue #51, FP8 build only, off by default): draft with the checkpoint's own MTP head
            # through upstream NEXTN, no source change. One request, tok/s at 24 / 7.3K / 52K / 107K / 176K / 223K input
            # tokens: plain 40.0 / 39.5 / 38.5 / 37.4 / 38.3 / 37.7, 2 steps 75.6 / 69 / 54.3 / 42.2 / 35.3 / 28.6,
            # 3 steps 84.3 / 69.3 / 59.9 / 46.3 / 39.3 / 35.5. The draft wins to about 107K (2 steps) or 176K (3 steps)
            # and loses past that, which is why the single-user 256K default stays plain. HumanEval 157 / 158 / 157 of
            # 164 and ARC 158 of 164 on every arm, needle grid to 210K 11 / 12 / 11 of 12, turn cache 0 re-reads on
            # every arm, pool 1.54M -> 1.13M / 1.11M tokens.
            if [[ -n "${QWEN36_MTP_STEPS:-}" && "${QWEN36_MTP_STEPS}" != "0" ]]; then
                case "$QWEN36_MTP_STEPS" in 1|2|3) ;; *) echo "ERROR: QWEN36_MTP_STEPS must be 1, 2 or 3" >&2; exit 2 ;; esac
                [[ "$QUANT" == "compressed-tensors" ]] || { echo "ERROR: QWEN36_MTP_STEPS needs the FP8 build (MODEL=.../Qwen3.6-35B-A3B-FP8)" >&2; exit 2; }
                EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm NEXTN --speculative-num-steps $QWEN36_MTP_STEPS --speculative-eagle-topk 1 --speculative-num-draft-tokens $((QWEN36_MTP_STEPS + 1))"
            fi
            # Patch 110 (2026-11-01): cache-hit extends of <= 256 new tokens through the split-KV verify kernel in
            # 64-row chunks. Warmed agentic turns 1 / 64 / 256 new tokens 412 / 331 / 286 -> 79 / 108 / 151 ms at 52K
            # and 755 / 583 / 450 -> 72 / 105 / 164 ms at 104K cached; needle across a turn 6/6, caps 5/5.
            # EXTEND_SPLITKV_MAX=0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${EXTEND_SPLITKV_MAX:-256}"
            # Patch 108 fp8 QK dot in extend attention (gate 2026-11-02, same session, default first): cold prefill
            # 15.4 -> 12.8 s at 58K and 117 -> 73.5 s at 197K (-17 % / -37 %), 7.3K unchanged; warmed turns unchanged (routed);
            # natural needle 6/6 and 256K reasoning probe 6/6 on both arms, caps 5/5 both. EXTEND_FP8_QK=0 restores the upcast.
            export SGLANG_EXTEND_FP8_QK="${EXTEND_FP8_QK:-1}"
            # Extend tile 32,32,4 at head dim 256 (patch 175, issue #18, four boots on the AWQ build): cold prefill
            # 11.7 -> 10.8 s at 58K and 57.5 -> 49.8 s at 175K tokens, a turn of 8,192 tokens behind 176K 2.82 -> 2.48 s,
            # decode unchanged. Needles 32K-224K x 3 depths 9/9 per boot (224K 89 -> 76 s), the 176K two-needle probe
            # 6/6 per boot (greedy, 2 cold + 3 cached at T=1.0), caps 5/5; greedy text can differ (the reduction order
            # changes). EXTEND_TILE_BY_DIM= (empty) restores 64,64,4.
            export SGLANG_EXTEND_TILE_BY_DIM="${EXTEND_TILE_BY_DIM-256:32,32,4}"
            REASONING="--reasoning-parser qwen3"
            TOOL_CALL_PARSER="qwen3_coder"
            WARMUP="--skip-server-warmup"
            OVERLAP=""
            # cuda-graph ON: DeltaNet+MoE dispatch-bound M=1 decode → ~2.35x
            # (qwen36-moe 26 → 61.2 tok/s; recurrent-state capture bit-exact vs OFF;
            # 3/3 capabilities incl. thinking+vision). Also applies to REAM-A3B
            # (served via this preset with a MODEL= override).
            CUDA_GRAPH=""
            ;;
        qwen35)
            # CUDA graphs disabled: private-pool reservations (~2.2 GiB) fragment
            # VRAM and cause OOM at 32K+ context (confirmed 2026-04-18).  For
            # 256K single-user we need every MiB for KV cache — graphs also
            # violate the RDNA4 default (see rules-for-agents.md).
            MODEL="${MODEL:-$MODELS_DIR/Qwen3.5-27B-AWQ-4bit-calibrated}"
            # 2026-05-08 — bf16 required (same fix as qwen36-27b/qwen36-moe).
            # Qwen3.5-arch decode kernels expect bf16 throughout; default fp16
            # leaks "Mismatched type for col0 between then block (bf16) and
            # else block (fp16)" Triton compile crash 3s after Application
            # startup complete. Surfaced via R9700 sweep 2026-05-08.
            DTYPE="bfloat16"
            # 2026-05-08 — DECODE_STEPS=8 (was 32). Same fix as qwen36-27b
            # (commit 6de2ff9). Qwen3.5-arch + per-Linear AWQ + DeltaNet
            # hybrid + DECODE_STEPS=32 produces unstable/slow thinking
            # generation on RDNA4. =8 (matching qwen36-moe sister) is the
            # proven-safe value across the family.
            CTX=262144; MEM=0.80; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=8
            CUDA_GRAPH="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
            MAMBA_CACHE="--max-mamba-cache-size 8"
            # R97-R (2026-11-01, user decision): hybrid radix cache on extra_buffer (64-token Mamba state grid, overlap on)
            # so agentic turns hit the cached state at the exact prompt end — see the qwen38 block. Gates on this preset
            # (benchmarks/profiling/hybrid-cache-extra-buffer-fleet-2026-11-01.md): 1-token agentic turn 6.5 / 4.4 / 11.7 s -> 0.28 / 0.77 / 1.38 s at 6.5K / 52K / 104K cached;
            # single-message needle grid identical; across-turn cells shuffle through the thinking cap on both arms.
            # MAMBA_CACHE_STRATEGY=no_buffer restores the old behaviour.
            EXTRA_ARGS="${EXTRA_ARGS:-} --mamba-radix-cache-strategy ${MAMBA_CACHE_STRATEGY:-extra_buffer}"
            [[ "${MAMBA_CACHE_STRATEGY:-extra_buffer}" == "no_buffer" ]] && EXTRA_ARGS="$EXTRA_ARGS --disable-overlap-schedule"
            # Patch 110 (2026-11-02 gate): cache-hit extends of <= 256 new tokens through the split-KV verify kernel in
            # 64-row chunks. Warmed agentic turns 1 / 64 / 256 new tokens 681 / 578 / 595 -> 270 / 323 / 431 ms at 52K and 1,218 / 837 / 867 -> 259 / 339 / 466 ms at 104K cached; needle across a turn equal
            # (every miss is a finish=length thinking-cap cell on both arms), caps 5/5. EXTEND_SPLITKV_MAX=0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${EXTEND_SPLITKV_MAX:-256}"
            # Patch 108 fp8 QK dot in extend attention (gate 2026-11-02, same session, default first): cold prefill
            # 56.1 -> 49.6 s at 58K and 361 -> 241 s at 197K (-12 % / -33 %), 7.3K unchanged; warmed turns unchanged (routed);
            # natural needle 3/6 -> 4/6 (every miss a thinking-cap cell, the same 131K cells on both arms), 256K reasoning
            # probe 6/6 on both arms, caps pass. EXTEND_FP8_QK=0 restores the upcast.
            export SGLANG_EXTEND_FP8_QK="${EXTEND_FP8_QK:-1}"
            # pi/little-coder sends a `developer` role the stock template rejects (-> SGLang
            # 400 -> empty 2s rollout); remap dev->system (was \$MODEL/chat_template.jinja).
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/qwen3.5_devrole_chat_template.jinja"
            REASONING="--reasoning-parser qwen3"
            TOOL_CALL_PARSER="qwen3_coder"
            OVERLAP=""
            ;;
        coder-reap-25b)
            # Cerebras Qwen3-Coder-REAP-25B-A3B — REAP-pruned Coder-30B (arxiv:2510.13999).
            # 128 → ~96 experts, ~25B params, base "Qwen3-Coder-30B-A3B-Instruct".
            # Default path = our self-calibrated AWQ (native AWQ post CT→AWQ conversion).
            MODEL="${MODEL:-$MODELS_DIR/Qwen3-Coder-REAP-25B-A3B-AWQ-native}"
            if [[ -f "$MODEL/config.json" ]] && \
               grep -q '"quant_method": *"compressed-tensors"' "$MODEL/config.json" 2>/dev/null; then
                QUANT="compressed-tensors"
            else
                QUANT="moe_wna16"
            fi
            DTYPE="bfloat16"
            CTX=262144; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=8; MEM=0.85
            # NO --reasoning-parser: Qwen3-Coder-REAP-25B is a NON-thinking coder (pruned
            # from Coder-30B-Instruct, emits no </think>) — the qwen3 reasoning parser then
            # routed ALL output to reasoning_content, leaving `content` EMPTY, so the opencode
            # agent saw nothing → 0/6 empty diffs on the SWE-bench fleet smoke (2026-05-30).
            # Healthy coder-30b sets no reasoning parser; match it (REASONING stays "").
            TOOL_CALL_PARSER="qwen3_coder"
            OVERLAP=""
            # cuda-graph ON: REAP prune of Coder-30B-A3B = same pure-attention MoE
            # family, same dispatch-bound M=1 decode → cuda-graph ~2.3x (see coder-30b).
            CUDA_GRAPH=""
            ;;
        qwen38|qwen38-27b)
            # Qwen3.8-27B official FP8 (Qwen/Qwen3.8-27B-FP8, released 2026-08).
            # Dense DeltaNet+attn hybrid VL with native VIDEO and in-checkpoint
            # MTP; declares Qwen3_5ForConditionalGeneration / model_type
            # qwen3_5 — Qwen3.5-family, existing patch set applies (donor:
            # qwen36-27b). Gated attention (attn_output_gate, swish) is handled
            # by qwen3_5.py (q_proj is 2x wide). Vendor FP8: quant_method=fp8,
            # dynamic e4m3 activations; vision tower / DeltaNet state
            # projections / lm_head+embeddings stay BF16 via
            # modules_to_not_convert.
            #
            # MAX_RUNNING=1 is LOAD-BEARING (3090 measurement 2026-08-18,
            # reproduced here): 48/64 layers replicate DeltaNet recurrent state
            # per slot and the untied 248,320-vocab head is BF16 —
            # MAX_RUNNING=8 collapses max_total_num_tokens to ~32K against the
            # 262144 claim; at 1 the pool is ~2.7x the full context. Read
            # max_total_num_tokens from /get_server_info instead of trusting
            # the context flag when raising it.
            MODEL="${MODEL:-/data/models/Qwen3.8-27B-FP8}"
            QUANT="fp8"
            # bf16 required for Qwen3.5-arch decode kernels (same rule as
            # qwen36-27b / qwen36-moe).
            DTYPE="bfloat16"
            CTX=262144; MEM=0.85; MAX_RUNNING=1; CHUNKED=8192; DECODE_STEPS=8
            # cuda-graph ON (bs=1 only, MAX_RUNNING=1). The inherited "dense
            # DeltaNet is compute-bound at M=1" policy (qwen36-27b AWQ,
            # 2026-06-14) does not hold for the vendor-FP8 27B: same-server
            # A/B 2026-09-19 (v0.5.18, 3 runs/point) off->on decode 16.9->22.5
            # (24 tok), 16.9->22.2 (6.5K), 16.8->21.6 (52K), 16.0->20.2 tok/s
            # (176K input) = +26..33%; temp-0 outputs byte-identical, 5/5
            # capability probe, capture 0.29 GB. Receipt:
            # benchmarks/qwen38-27b-fp8/graph-ab-2026-09-19.json.
            CUDA_GRAPH=""
            # single-user default; an EXTRA_ARGS --cuda-graph-max-bs-decode N (multi-user A/Bs) must win, so only
            # append the 1 when the caller did not set one (argparse keeps the last occurrence)
            # (2 to 4 request slots raise both this and the state slots after the CLI overrides, issue #69)
            _Q38_GRAPH_BS_PRESET=""
            [[ "${EXTRA_ARGS:-}" == *--cuda-graph-max-bs-decode* ]] || { EXTRA_ARGS="${EXTRA_ARGS:-} --cuda-graph-max-bs-decode 1"; _Q38_GRAPH_BS_PRESET=1; }
            MAMBA_CACHE="--max-mamba-cache-size 8"
            # R97-Q (patch 108, 2026-11-01): the gfx1201 extend-attention prefix QK runs as an fp8 WMMA dot
            # (q downcast to the FP8 cache dtype, what every non-RDNA platform does) instead of upcasting K to
            # bf16. Same-session no-spec A/B: cold prefill 47.2 -> 40.8 s at 58K and 332 -> 211 s at 197K,
            # 1-token cache-hit turn 3.08 -> 2.20 s at 52K and 10.1 -> 5.7 s at 176K cached, needle grid 9/9
            # on both arms, capabilities 5/5. EXTEND_FP8_QK=0 restores the bf16-upcast QK.
            export SGLANG_EXTEND_FP8_QK="${EXTEND_FP8_QK:-1}"
            # RAD-1 (patch 121): the DeltaNet projections run head-sharded over the two ranks (the upstream
            # layout) instead of replicated per rank (patch 045): each rank reads half of in_proj_qkvz / out_proj
            # per step and owns half of the heads' recurrent state. Same-session A/B, no speculation: decode
            # 23.3 / 22.9 / 22.2 / 20.5 -> 26.9 / 26.3 / 25.3 / 23.2 tok/s at 24 / 7.3K / 58K / 197K input, cold
            # prefill 1798 / 1460 / 945 -> 2125 / 1658 / 1024 tok/s, KV pool 525,548 -> 735,510 tokens. DSpark:
            # 45.2 -> 47.2 tok/s at 24 tokens (the one depth where both arms decode the same continuation),
            # copy-heavy decode 109.8 -> 120.7 tok/s at equal accept length, pool 206,324 -> 430,725 tokens (the
            # 208K needle prompt fits only on the split). Capabilities 4/4 and needle 9/9 where the prompt fits
            # on both arms; cache-hit consistency probe 5/8 beyond the fresh floor against 7/8 on the replicated
            # control. A build served through QUANT_OVERRIDE keeps the replicated layout until its own gate;
            # the Quark MXFP4 comparison checkpoint passed it (decode 29.9 / 29.6 / 28.0 / 25.2 -> 34.3 / 33.6 /
            # 31.8 / 28.4 tok/s, cold prefill 800 / 728 / 572 -> 958 / 854 / 646, pool 953,836 -> 1,091,094,
            # capabilities 4/4, needle 9/9). DELTANET_TP_SPLIT=0 restores the replicated layout.
            if [[ -z "${QUANT_OVERRIDE:-}" || "${QUANT_OVERRIDE:-}" == "quark" ]]; then
                export SGLANG_RDNA4_DELTANET_TP_SPLIT="${DELTANET_TP_SPLIT:-1}"
            fi
            # RAD-22 / RAD-5a / RAD-23 (patches 122-124): the one-row decode step runs the native HIP W8A16 GEMV for
            # the block-FP8 linears, GemmaRMSNorm on the one-launch Triton kernel and the DeltaNet in_proj_ba on
            # the one-launch Triton bf16 GEMV. Same-session confirmation of the three together against two
            # controls, no speculation: decode 26.7 / 26.3 / 25.4 / 23.2 -> 34.3 / 33.6 / 32.1 / 28.7 tok/s at
            # 24 / 7.3K / 58K / 197K input, cold prefill 2121 / 1658 / 1026 -> 2334 / 1784 / 1072 tok/s, KV pool
            # unchanged (735,510), capabilities 5/5, needle 9/9, cache-hit consistency inside the control's band.
            # DSpark: cycle 57.1 / 64.8 / 71.0 / 91.0 -> 50.8 / 58.6 / 64.8 / 85.0 ms on a forced equal-length ladder,
            # copy-heavy decode +10-12 % on the four targets with identical output, capabilities 5/5, needle 9/9.
            # Greedy text differs from the control on 5 of 6 probes (fp32 accumulation order). The FP8
            # checkpoint only: a QUANT_OVERRIDE build keeps the Triton path. FP8_GEMV=0, TRITON_GEMMA_RMSNORM=0
            # and SKINNY_BA_GEMV=0 restore the previous kernels one by one.
            if [[ -z "${QUANT_OVERRIDE:-}" ]]; then
                export SGLANG_RDNA4_FP8_GEMV="${FP8_GEMV:-1}"
                export SGLANG_RDNA4_TRITON_GEMMA_RMSNORM="${TRITON_GEMMA_RMSNORM:-1}"
                export SGLANG_RDNA4_SKINNY_BA_GEMV="${SKINNY_BA_GEMV:-1}"
            fi
            # Issue #37 (patch 141): a prefix-cache hit repeats the cold prefill bit for bit. Above 16 rows the
            # DeltaNet in_proj_ba runs one fixed Triton tile instead of rocBLAS (whose solution, and fp32 summation
            # order, follows the row count), and the GDN chunk kernel writes an off-grid checkpoint in fp32 instead
            # of the bf16 per-chunk copy. Teacher-forced logprobs after a hit at 25.6K and 132K, restored at chunk
            # boundaries, off them and at off-grid prompt ends: 100 % identical to cold (was 0.4 % off the chunk
            # grid, mean 0.02 nats); prefill unchanged (+/-0.1 %), needle 9/9, capabilities 5/5 on both presets.
            # BA_ROW_INVARIANT=0 / GDN_FP32_SNAPSHOT=0 restore rocBLAS and the bf16 gather.
            export SGLANG_RDNA4_GDN_FP32_SNAPSHOT="${GDN_FP32_SNAPSHOT:-1}"
            if [[ -z "${QUANT_OVERRIDE:-}" ]]; then
                export SGLANG_RDNA4_BA_ROW_INVARIANT="${BA_ROW_INVARIANT:-1}"
            fi
            # RAD-27 (patch 125): the speculative target verify reads the K/V prefix once per KV head (GQA-grouped
            # split-KV prefix stage, six query heads per program) instead of once per query head. Same session,
            # two boots per side, sampled 400-token ladder, cycle at 24 / 7.3K / 58K / 197K input: DSpark 50.9 /
            # 58.4 / 64.5 / 85.0 -> 51.7 / 59.1 / 61.1 / 67.2 ms, DFlash2 46.2 / 48.5 / 54.5 / 74.8 -> 47.0 / 49.0 /
            # 51.2 / 57.1 ms. The verify runs in one captured graph, so one geometry serves every depth: +0.6-0.9 ms
            # below 8K tokens, -3.4 ms at 58K, -17.7 ms at 197K. Capabilities 5/5 and needle 9/9 on both
            # algorithms, greedy ladders start with the control's text at all four depths. Inert without a
            # speculative target worker; the FP8 checkpoint only. VERIFY_GQA=0 restores the per-head stage.
            if [[ -z "${QUANT_OVERRIDE:-}" ]]; then
                export SGLANG_RDNA4_VERIFY_GQA="${VERIFY_GQA:-1}"
            fi
            # RAD-28 (patch 126): the DSpark drafter's block forward (8 rows over five 2048-token sliding-window
            # layers) runs through the split-KV prefix stage with the extend kernel's window rule instead of
            # walking the window serially per head. Same session, two boots per side, sampled 400-token ladder,
            # DSpark cycle at 24 / 7.3K / 58K / 197K input: 51.7 / 59.1 / 61.1 / 67.3 -> 50.8 / 51.7 / 53.7 /
            # 59.9 ms; the draft propose stage 9.4 / 16.2 / 16.2 / 16.2 -> 8.5 / 8.5 / 8.5 / 8.6 ms, the target
            # verify unchanged. Capabilities 5/5, needle 9/9; greedy accept length over 24 prompts 3.82 -> 3.79
            # (x0.99, a control that repeats to the token across boots). Inert without a causal sliding-window
            # verify layer (DFlash2 and the no-spec preset never reach it); the FP8 checkpoint only.
            # SPLITKV_WINDOW=0 restores the extend kernel; SPLITKV_WINDOW_SPLITS=0 lets the kernel pick the split
            # count from the window.
            if [[ -z "${QUANT_OVERRIDE:-}" ]]; then
                export SGLANG_RDNA4_SPLITKV_WINDOW="${SPLITKV_WINDOW:-1}"
                export SGLANG_RDNA4_SPLITKV_WINDOW_SPLITS="${SPLITKV_WINDOW_SPLITS:-16}"
            fi
            # RAD-29 (patch 128): block-FP8 linears on 2..32 rows (the speculative verify block, short prefill
            # tails) run the native HIP W8A16 WMMA GEMM: it reads the bf16 activation directly, so the activation
            # quantiser launch goes away and the rows keep the numeric class of the one-row decode GEMV. Same
            # session, two boots per side in both orders, sampled 400-token ladder, DSpark cycle at 24 / 7.3K /
            # 58K / 197K input: 50.8 / 51.7 / 53.8 / 59.9 -> 46.9 / 47.6 / 49.7 / 56.0 ms; canonical DSpark sweep
            # on equal completion tokens 50.8 / 72.3 / 66.7 / 50.7 -> 58.9 / 78.8 / 72.3 / 59.0 tok/s. Capabilities
            # 5/5, needle 9/9; greedy accept length over 24 prompts 3.79 -> 3.77 (x0.995, a control that repeats
            # to the token across boots). No-spec canonical rows stay within 0.7 % of the control with identical
            # greedy text (one-row decode never reaches the kernel). Needs scripts/build_fp8_gemm_bf16.sh; the
            # FP8 checkpoint only. FP8_GEMM_BF16=0 restores the quantiser and the Triton tile.
            if [[ -z "${QUANT_OVERRIDE:-}" ]]; then
                export SGLANG_RDNA4_FP8_GEMM_BF16="${FP8_GEMM_BF16:-1}"
            fi
            # RAD-25 (patch 129): decode-sized tensor-parallel all-reduces run the in-graph one-stage custom
            # all-reduce instead of RCCL. Its staging buffer is allocated uncached: on cards linked over PCIe only,
            # the peer reads the previous payload out of a PyTorch-pool buffer (RAD-2). Inputs that do not fit
            # the buffer (prefill chunks) stay on RCCL. Same session, two boots per side in both orders: no-spec
            # canonical sweep at 24 / 7.3K / 58K / 197K input 34.3 / 33.7 / 32.1 / 28.7 -> 35.0 / 34.4 / 32.7 /
            # 29.2 tok/s with identical greedy text on 6 of 6 probes; DSpark cycle on the sampled 400-token ladder
            # 46.9 / 47.6 / 49.8 / 56.0 -> 46.4 / 47.1 / 49.3 / 55.5 ms, canonical DSpark sweep 59.0 / 78.8 /
            # 72.5 / 59.1 -> 59.7 / 79.6 / 73.2 / 59.6 tok/s on equal completion tokens, greedy accept length
            # over 24 prompts unchanged (3.767), capabilities 5/5, needle 9/9, VRAM within 2 MiB per card. The
            # FP8 checkpoint only. ENABLE_CUSTOM_ALL_REDUCE=0 restores RCCL.
            if [[ -z "${QUANT_OVERRIDE:-}" && "${ENABLE_CUSTOM_ALL_REDUCE:-1}" == "1" ]]; then
                CUSTOM_AR=""
                export SGLANG_USE_1STAGE_ALLREDUCE="${SGLANG_USE_1STAGE_ALLREDUCE:-1}"
            fi
            # RAD-30 (patch 130): the attention-TP sum of a two-rank group stays in BF16 on the wire instead of
            # the FP32 detour (cast up, reduce, cast down). With two addends the FP32 sum rounded back to BF16
            # is the correctly rounded BF16 sum, so no bit changes: greedy output equal to the token on every
            # comparison of eight boots (canonical sweep, forced ladder, six texts at short depth and at 196K,
            # 48 accept-probe documents). Same session, two boots per side in both orders: cold prefill at 7.3K /
            # 58K / 197K input 3.13 / 32.8 / 184.1 -> 2.64 / 28.7 / 171.0 s; no-spec canonical sweep at 24 /
            # 7.3K / 58K / 197K 35.0 / 34.3 / 32.8 / 29.3 -> 35.6 / 34.9 / 33.3 / 29.6 tok/s; DSpark cycle on the
            # sampled 400-token ladder 46.42 / 47.10 / 49.24 / 55.56 -> 45.49 / 46.15 / 48.13 / 54.60 ms at equal
            # accept length; capabilities 5/5, needle 9/9, VRAM 27-158 MiB per card lower. Measured on the FP8
            # checkpoint. SGLANG_HIP_BF16_ATTN_SUM=0 restores the FP32 detour.
            if [[ -z "${QUANT_OVERRIDE:-}" ]]; then
                export SGLANG_HIP_BF16_ATTN_SUM="${SGLANG_HIP_BF16_ATTN_SUM:-1}"
            fi
            # RAD-10c (patch 131): prefill chunks of 257 rows or more run one HIP prefill attention kernel per
            # layer (tiled one-pass softmax over prefix and chunk, ported from radiance's Apache-2.0 source)
            # instead of the Triton extend kernel; shorter extends keep the extend split-KV route. "qk8" forms
            # QK from the fp8 cache keys like the extend kernel under EXTEND_FP8_QK=1, "exact" keeps the BF16
            # product. Same session, two boots per side in both orders, qk8: no-spec cold prefill at 7.3K / 58K /
            # 197K input 2.64 / 28.8 / 171.4 -> 2.58 / 22.4 / 97.0 s, first token on a cache hit unchanged
            # (115 ms at 197K), canonical decode within 0.5 %; DSpark cold prefill 2.75 / 29.4 / 173.9 -> 2.62 /
            # 22.7 / 98.0 s, verify cycle within 0.3 %, greedy accept length over 96 paired documents 3.804 ->
            # 3.806; capabilities 5/5 and needle 9/9 on both. Needs scripts/build_prefill_attn_hip.sh; the FP8
            # checkpoint only. With EXTEND_FP8_QK=0 the default is off, so that knob still restores the upcast on
            # every prefill path; SGLANG_HIP_PREFILL_ATTN=off restores the Triton extend kernel.
            if [[ -z "${QUANT_OVERRIDE:-}" ]]; then
                if [[ "${EXTEND_FP8_QK:-1}" == "1" ]]; then
                    export SGLANG_HIP_PREFILL_ATTN="${SGLANG_HIP_PREFILL_ATTN:-qk8}"
                else
                    export SGLANG_HIP_PREFILL_ATTN="${SGLANG_HIP_PREFILL_ATTN:-off}"
                fi
                export SGLANG_HIP_PREFILL_ATTN_MIN_ROWS="${SGLANG_HIP_PREFILL_ATTN_MIN_ROWS:-257}"
            fi
            # RAD-15 (patch 127), opt-in: INT8_LM_HEAD=1 ends the one-row decode graph at the hidden state and
            # serves greedy requests with no logit processing from an int8 copy of the LM head with a proven
            # arg-max window; every other step and every step the filter cannot prove runs the bf16 head.
            # No-spec server only (the filter stays off under a speculative worker and logs why). Same session,
            # both boot orders, canonical no-spec sweep at temperature 0: 34.4 / 33.6 / 32.1 / 28.8 -> 35.3 /
            # 34.4 / 32.7 / 29.2 tok/s at 24 / 7.3K / 58K / 197K input, greedy text identical on every probe,
            # sampled requests unchanged. Costs 0.63 GiB per card (KV pool 735,510 -> 692,246 tokens). Off by
            # default until the sampling path has its own window; needs scripts/build_lm_head_int8.sh. The FP8
            # checkpoint only.
            if [[ -z "${QUANT_OVERRIDE:-}" && "${INT8_LM_HEAD:-0}" == "1" ]]; then
                export SGLANG_RDNA4_INT8_LM_HEAD=1
            fi
            # R97-R (2026-11-01): hybrid radix cache on the extra_buffer strategy (64-token Mamba state grid,
            # overlap scheduling on). Under the HIP default no_buffer (patch 073) a state exists only at chunk
            # ends / prompt end, and the chat template's history `<think>\n` -> `\n\n` merge makes every
            # follow-up turn diverge one token before the primed prompt end, so each turn recomputed up to 8K
            # tokens: 1-token turn 3.65 s -> 0.11 s at 6.6K, 2.2 -> 0.28 s at 52K, 6.8 -> 0.52 s at 104K,
            # 5.7 -> 0.82 s at 176K; needle grids 6/6 single and across a turn boundary, caps 5/5, pool unchanged.
            # MAMBA_CACHE_STRATEGY=no_buffer restores the old behaviour (auto also resolves to it on HIP; an
            # explicit no_buffer must also disable overlap scheduling or SGLang asserts at resolve time).
            EXTRA_ARGS="${EXTRA_ARGS:-} --mamba-radix-cache-strategy ${MAMBA_CACHE_STRATEGY:-extra_buffer}"
            [[ "${MAMBA_CACHE_STRATEGY:-extra_buffer}" == "no_buffer" ]] && EXTRA_ARGS="$EXTRA_ARGS --disable-overlap-schedule"
            # Patch 110 (2026-11-01): cache-hit extends of <= 256 new tokens (the extra_buffer tail recompute
            # plus the new turn) run through the split-KV verify kernel in 64-row chunks, in the extend kernel's
            # own QK numerics class (fp8 QK here). Warmed, same-session agentic turns: 1 / 64 / 256 new tokens
            # 231 / 265 / 307 -> 109 / 165 / 255 ms at 52K cached and 600 / 625 / 643 -> 168 / 275 / 363 ms at
            # 176K; neutral at 6.6K; needle across a turn boundary 6/6, caps 5/5. EXTEND_SPLITKV_MAX=0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${EXTEND_SPLITKV_MAX:-256}"
            # DSpark speculative decoding is the qwen38 default since 2026-09-27:
            # RedHatAI/Qwen3.8-27B-speculator.dspark (gamma 8, sliding-window
            # draft) converted to the SGLang flat layout by
            # scripts/convert_dspark_speculators_config.py, served through the
            # split-KV verify kernel (patch 100; the DSpark worker's pp_proxy_tensors fix,
            # our former patch 099, is upstream since v0.5.22).
            # Same-server ladder vs no-spec: 60-tok 80 vs 22 tok/s, thinking 60
            # vs 22, 49K 32 vs 21, 150K 25 vs 20; validate_capabilities 5/5.
            # Canonical sweep on this preset (decode_ab, 5-run, think-off, patches
            # 121-126): 50.8 / 72.5 / 66.8 / 50.7 tok/s at 24 / 7.3K / 58K / 197K
            # input vs 34.3 / 33.6 / 32.1 / 28.7 no-spec (2026-09-27, 3-run: 35.5 /
            # 44.5 / 31.6 / 31.9 vs 22.5 / 22.2 / 21.4 / 20.0; thinking on
            # 34.5 @64 tok, 45.6 @58K). Memory: the draft weights + draft KV
            # pool shrink the target pool (530K -> 239K tokens @mem0.88 on the replicated
            # DeltaNet layout; 735K -> 431K on the RAD-1 split below), and
            # the aux-hidden-state capture for the 8 draft input layers adds a
            # ~80 KB/token prefill transient, so mem 0.90 OOMs in decode and
            # mem 0.88 OOMs a 58K prefill at chunk 8192 — 0.88 + chunk 4096 is
            # the validated pair (serves the 197K canonical point; the evals'
            # prefills are 97% cache hits, so the chunk size costs them nothing).
            # QWEN38_SPEC=0 restores the no-spec server (mem 0.85, chunk 8192,
            # 735K pool on the split layout) for true 256K work. Receipts:
            # benchmarks/qwen38-27b-fp8/dspark-*.json, results.json.
            # Looped Qwen3.8 (patch 154, opt-in: QWEN38_LOOP=2..8 passes over layers 24..39; github.com/jasontitus/
            # loopedqwen v3.1 adapter, MIT): on 36 paired SWE-bench Lite instances T=2 resolved 21 against stock's
            # 23 (not significant) with half the thinking, a third fewer turns and 0.73x the session time; HumanEval
            # 161 vs 159, ARC 158 vs 161 of 164. Decode runs at ~0.6x (the extra pass is unfused). The loop forward
            # does not capture the draft's hidden states, so it serves without DSpark. QWEN38_LOOP_CKPT overrides the
            # adapter, QWEN38_LOOP_CD=w adds LoopCD-Hidden (every row). Receipts: benchmarks/qwen38/loopedqwen-2026-12-02/.
            if [[ -n "${QWEN38_LOOP:-}" && "${QWEN38_LOOP}" != "1" && "${QWEN38_LOOP}" != "0" ]]; then
                export SGLANG_RDNA4_QWEN38_LOOP_PASSES="$QWEN38_LOOP"
                export SGLANG_RDNA4_QWEN38_LOOP_CKPT="${QWEN38_LOOP_CKPT:-/data/models/Looped-Qwen3.8-27B-v3.1/ckpt_200.safetensors}"
                [[ -f "$SGLANG_RDNA4_QWEN38_LOOP_CKPT" ]] || { echo "[launch] qwen38: loop adapter not found at $SGLANG_RDNA4_QWEN38_LOOP_CKPT" >&2; exit 1; }
                [[ -n "${QWEN38_LOOP_CD:-}" ]] && export SGLANG_RDNA4_QWEN38_LOOP_CD="$QWEN38_LOOP_CD"
                if [[ "${QWEN38_SPEC:-1}" != "0" ]]; then
                    echo "[launch] qwen38: QWEN38_LOOP serves without the DSpark draft" >&2
                    QWEN38_SPEC=0
                fi
            fi
            if [[ "${QWEN38_SPEC:-1}" != "0" ]]; then
                QWEN38_DRAFT="${QWEN38_DRAFT:-/data/models/Qwen3.8-27B-speculator.dspark-sgl}"
                [[ -f "$QWEN38_DRAFT/config.json" ]] || { echo "[launch] qwen38: DSpark draft not found at $QWEN38_DRAFT (QWEN38_SPEC=0 for no-spec)" >&2; exit 1; }
                EXTRA_ARGS="${EXTRA_ARGS:-} --speculative-algorithm DSPARK --speculative-draft-model-path $QWEN38_DRAFT"
                MEM="${QWEN38_SPEC_MEM:-0.88}"
                CHUNKED="${QWEN38_SPEC_CHUNKED:-4096}"
            fi
            # Devrole remap template (ship template + developer->system remap
            # preamble, same technique as qwen36-27b): pi/little-coder and the
            # swebench scaffolds send a `developer` role the stock template
            # rejects ("Unexpected message role" -> 400).
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/qwen3.8_devrole_chat_template.jinja"
            REASONING="--reasoning-parser qwen3"
            TOOL_CALL_PARSER="qwen3_coder"
            OVERLAP=""
            ;;
        qwen36-27b)
            # Qwen3.6-27B (2026-04-21 release): DeltaNet+attn hybrid VL (3:1
            # linear/full pattern across 64 layers — same family as Qwen3.5-27B
            # and Qwen3.6-35B-A3B, NOT pure Dense), Qwen3_5 arch class.
            # Native AWQ converted from CT (6x faster than CT path, same recipe
            # as qwen36-moe).  Thinking + vision default; no audio.
            # A host that holds only the FP8 build serves it; the AWQ build stays the default where it is on disk.
            [[ -z "$MODEL" && ! -d "$MODELS_DIR/Qwen3.6-27B-AWQ-native-thinking-vision" && -d "$MODELS_DIR/Qwen3.6-27B-FP8" ]] && MODEL="$MODELS_DIR/Qwen3.6-27B-FP8"
            MODEL="${MODEL:-$MODELS_DIR/Qwen3.6-27B-AWQ-native-thinking-vision}"
            if [[ -f "$MODEL/config.json" ]] && \
               grep -q '"quant_method": *"compressed-tensors"' "$MODEL/config.json" 2>/dev/null; then
                QUANT="compressed-tensors"
            else
                QUANT="awq"
            fi
            # 2026-05-08 — bf16 required for Qwen3.5-arch decode kernels.
            # Default fp16 from line 35 leaks the bf16-vs-fp16 type-mismatch
            # in `triton_ops/decode_attention.py` ("Mismatched type for col0
            # between then block (bf16) and else block (fp16)") that crashes
            # the scheduler 3s after `Application startup complete`. Same
            # rule as qwen36-moe at line 193.
            DTYPE="bfloat16"
            # 2026-05-08 — DECODE_STEPS=8 (was 32). Sweep surfaced thinking-
            # mode scheduler death at 32; manual A/B (commit pending) on
            # R9700 with --decode-steps 8 confirmed clean thinking gen
            # (1024 tok, finish=stop, correct answer) where 32 crashed.
            # The bigger MoE sister (qwen36-moe) ships DECODE_STEPS=8 and
            # passes 3/3, so 8 is the proven-safe value across the family.
            # Cost: slightly slower batch decode; Benefit: thinking works.
            CTX=262144; MEM=0.80; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=8
            # FP8: 0.85 (issue #30). At 0.80 the token pool is 176,940, so a 197K prompt was refused inside the declared
            # 262,144 context. 0.85 gives 279,787: caps 5/5 before and after the deep requests, cold prefill 957 tok/s at
            # 197K, decode 17.0 / 15.7 / 15.2 tok/s at 24 / 176K / 254K input tokens, natural needle found at 210K and
            # 258K, 2.8 GiB of VRAM left on the fuller card, no fault or out-of-memory line. `--mem-fraction` overrides.
            [[ "$QUANT" == "compressed-tensors" ]] && MEM=0.85
            # AWQ: cuda-graph OFF. Dense DeltaNet 27B is GPU-bound at M=1 (no launch gap).
            # Measured 2026-06-14: even under EAGLE3 spec-decode, cuda-graph gives 0
            # help (18.3 ON vs 18.1 OFF) — the spec step is GPU-COMPUTE-bound (sequential
            # DeltaNet verify), not dispatch-bound, so there's nothing for a graph to
            # recover. Stays OFF.
            CUDA_GRAPH="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
            # FP8: CUDA graphs on (issue #53): decode 15.6 / 15.5 / 15.5 / 14.8 -> 17.0 / 16.8 / 16.7 / 15.6 tok/s at
            # 24 / 7.3K / 29K / 176K input tokens, greedy text identical to eager, caps 5/5, needle 9 of 9 through 170K.
            # DISABLE_CUDA_GRAPH=1 turns them off.
            [[ "$QUANT" == "compressed-tensors" ]] && CUDA_GRAPH=""
            MAMBA_CACHE="--max-mamba-cache-size 8"
            # R97-R (2026-11-01): hybrid radix cache on extra_buffer (64-token Mamba state grid, overlap on) — see the
            # qwen38 block. Same gates on this preset: 1-token agentic turn 4.80 / 3.45 / 11.4 s -> 0.28 / 0.75 / 1.34 s
            # at 6.5K / 52K / 104K cached, needle grids 6/6 single and across a turn boundary, caps 5/5, pool unchanged.
            # MAMBA_CACHE_STRATEGY=no_buffer restores the old behaviour.
            EXTRA_ARGS="${EXTRA_ARGS:-} --mamba-radix-cache-strategy ${MAMBA_CACHE_STRATEGY:-extra_buffer}"
            [[ "${MAMBA_CACHE_STRATEGY:-extra_buffer}" == "no_buffer" ]] && EXTRA_ARGS="$EXTRA_ARGS --disable-overlap-schedule"
            # QWEN36_MTP_STEPS=1|2|3 (issue #51, FP8 build only, off by default): draft with the checkpoint's own MTP head.
            # The draft's weights are charged to the pool budget and released after sizing, so at this preset's
            # fraction 2 steps leave a 48,307-token pool; the draft mode therefore runs at 0.91 (pool 171,725 tokens,
            # 1.9 GiB free per card after decode) and declares a 163,840-token context. One request at 24 / 7.3K / 52K /
            # 107K input tokens: 17.4 / 17.3 / 16.9 / 16.5 tok/s plain against 32.9 / 34.2 / 27.3 / 25.3 at 2 steps;
            # turn cache 0 re-reads on both. No quality run on this preset yet.
            if [[ -n "${QWEN36_MTP_STEPS:-}" && "${QWEN36_MTP_STEPS}" != "0" ]]; then
                case "$QWEN36_MTP_STEPS" in 1|2|3) ;; *) echo "ERROR: QWEN36_MTP_STEPS must be 1, 2 or 3" >&2; exit 2 ;; esac
                [[ "$QUANT" == "compressed-tensors" ]] || { echo "ERROR: QWEN36_MTP_STEPS needs the FP8 build (MODEL=.../Qwen3.6-27B-FP8)" >&2; exit 2; }
                EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm NEXTN --speculative-num-steps $QWEN36_MTP_STEPS --speculative-eagle-topk 1 --speculative-num-draft-tokens $((QWEN36_MTP_STEPS + 1))"
                MEM=0.91; CTX=163840
            fi
            # Patch 110 (2026-11-01): cache-hit extends of <= 256 new tokens through the split-KV verify kernel in
            # 64-row chunks (bf16-upcast QK here, matching the extend kernel). Warmed agentic turns 1 / 64 / 256 new
            # tokens 668 / 548 / 596 -> 273 / 329 / 442 ms at 52K and 1,223 / 843 / 867 -> 259 / 340 / 472 ms at 104K
            # cached; needle across a turn boundary 6/6, caps 5/5. EXTEND_SPLITKV_MAX=0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${EXTEND_SPLITKV_MAX:-256}"
            # Patch 108 fp8 QK dot in extend attention (gate 2026-11-02, same session, default first): cold prefill
            # 56.1 -> 49.6 s at 58K and 357 -> 240 s at 197K (-12 % / -33 %), 7.3K unchanged; warmed turns unchanged (routed);
            # natural needle 6/6 and 256K reasoning probe 6/6 on both arms, caps 5/5 both. EXTEND_FP8_QK=0 restores the upcast.
            export SGLANG_EXTEND_FP8_QK="${EXTEND_FP8_QK:-1}"
            # Extend tile 32,32,4 at head dim 256 (patch 175, issue #18, eight boots on the FP8 build): cold prefill
            # 40.2 -> 38.2 s at 58K and 173.6 -> 157.3 s at 175K tokens, a turn of 8,192 tokens behind 176K 7.80 -> 6.66 s,
            # decode unchanged. Needles 32K-224K x 3 depths 9/9 per boot (224K 259 -> 232 s), the 176K two-needle probe
            # 8/8 per boot (greedy, 3 cold + 4 cached at T=1.0), caps 5/5; greedy text can differ (the reduction order
            # changes). EXTEND_TILE_BY_DIM= (empty) restores 64,64,4.
            export SGLANG_EXTEND_TILE_BY_DIM="${EXTEND_TILE_BY_DIM-256:32,32,4}"
            # pi/little-coder sends a `developer` role the stock Qwen3.6 template rejects
            # ("Unexpected message role" -> SGLang 400 -> empty 2s rollout); remap dev->system.
            CHAT_TEMPLATE="--chat-template $SCRIPT_DIR/qwen3.6_devrole_chat_template.jinja"
            REASONING="--reasoning-parser qwen3"
            TOOL_CALL_PARSER="qwen3_coder"
            OVERLAP=""
            ;;
        qwen3vl-32b)
            # Qwen3-VL-32B-Instruct: pure Dense (head_dim=128, no DeltaNet, no MoE).
            # Self-recal native AWQ from BF16 base via balanced_thinking_vision
            # recipe (am_thinking + llava_instruct + ultrachat + numina_math +
            # thestack_code, drop_images=True). 27h calib + max_shard_size="2GB"
            # save fix (2026-05-04 OOM lessons applied). Vision tower BF16 in
            # ignore list. Thinking + vision; no audio.
            # A host that holds only the FP8 build serves it; the AWQ build stays the default where it is on disk.
            [[ -z "$MODEL" && ! -d "$MODELS_DIR/Qwen3-VL-32B-AWQ-balanced" && -d "$MODELS_DIR/Qwen3-VL-32B-FP8" ]] && MODEL="$MODELS_DIR/Qwen3-VL-32B-FP8"
            MODEL="${MODEL:-$MODELS_DIR/Qwen3-VL-32B-AWQ-balanced}"
            QUANT="awq"
            DTYPE="bfloat16"
            CTX=32768; MEM=0.85; MAX_RUNNING=8; CHUNKED=4096; DECODE_STEPS=8
            # NO --reasoning-parser: thinking is OFF by default here (no </think> emitted),
            # and SGLang's qwen3 reasoning parser assumes 'reasoning until </think>' — so it
            # routed ALL output (incl. the <tool_call> XML) into reasoning_content, leaving
            # `content` EMPTY and the tool parser blind → 0/6 empty diffs (fleet smoke 2026-05-30).
            # Drop it for agentic/tool use; re-enable only with explicit thinking (emits </think>).
            TOOL_CALL_PARSER="qwen"
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --swa-full-tokens-ratio 0.0625"  # 3090 Track A: SWA sub-pool default 0.8 wastes KV; ratio floor=window+chunk (UNVALIDATED here)
            # FP8 build (MODEL=<fp8 dir>): CUDA graphs on (issue #53): decode 15.2 / 15.3 / 15.2 -> 20.6 / 19.9 / 19.3 tok/s at
            # 20 / 7.3K / 21K input tokens and 118.8 -> 147.0 at 8 requests, greedy text identical to eager, caps equal,
            # needle 6 of 6 through 25K. The AWQ build was not measured and stays eager. DISABLE_CUDA_GRAPH=1 turns them off.
            if [[ -f "$MODEL/config.json" ]] && grep -q '"quant_method": *"compressed-tensors"' "$MODEL/config.json" 2>/dev/null; then
                CUDA_GRAPH=""
            fi
            ;;
        nemotron-omni)
            # Nemotron-3-Nano-Omni-30B-A3B-Reasoning FP8 — NVIDIA Mamba2-Transformer
            # HYBRID MoE (128 experts, 6 active per token), ModelOpt per-tensor FP8,
            # full AVLM (text + image + video + audio via Parakeet) + thinking. The
            # first Mamba2 hybrid to run on the box. Arch
            # NemotronH_Nano_Omni_Reasoning_V3 is a registered EntryClass (loads as a
            # full AVLM, no override). Requires ALL of:
            #   - patch 043  HIP causal_conv1d  (external/CUDA conv1d absent on gfx1201)
            #   - patch 044  modelopt_fp8 ROCm allowlist  (native FP8 GEMM + Triton MoE)
            #   - patch 046  SSD divergent-ptr buffer-ops fix  (WITHOUT it the chunk-scan
            #     + chunk-state Triton kernels abort the AMD canonicalize-pointers pass
            #     the moment initial_states appears — i.e. any chunked prefill past one
            #     chunk — which capped usable context at ~8K. With 046 the kernels keep
            #     buffer ops ON and serve full context.)
            #   - `pip install librosa`  (hard dep of the Parakeet sound encoder)
            # modelopt_fp8 is NATIVE on RDNA4 via patch 044 (not upcast). KV is
            # Mamba-state-based (multi-million-token pool) so memory is not the limiter.
            # Context: 262144 (256K) — the nemotron_h llm backbone's max_position. The
            # config's top-level max_sequence_length=131072 is NOT the real ceiling; we
            # serve full 256K (SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 from
            # setup_rdna4_env permits the overwrite). bfloat16 compute (model is
            # bf16-native; fp16 risks SSM-state range overflow over the long recurrence).
            # Attention backend = TRITON flash (patch 047 fixes the hybrid-pool layer-0
            # crash that previously forced torch_native). Triton flash is the memory-
            # efficient path: validated full 256K (247K-tok prefill, full-token-usage
            # 0.07, ~109s, ~29 tok/s decode at 247K) with DEFAULT mem/chunked — no
            # capped-pool / tiny-chunk workarounds. torch_native is the math-SDPA
            # fallback (override ATTN_BACKEND=torch_native): correct but materializes
            # O(chunk x ctx) scores so it OOMs past ~150K and is far slower at long ctx.
            MODEL="${MODEL:-$MODELS_DIR/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8}"
            QUANT="modelopt_fp8"
            DTYPE="bfloat16"
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"
            CTX=262144; MEM=0.85; MAX_RUNNING=8; CHUNKED=4096; DECODE_STEPS=4
            # M=1 decode is launch/dispatch-bound across the whole 52-layer hybrid
            # (Mamba2 conv1d + SSD scan + MoE dispatch + attn) — the cuda-graph-OFF
            # decode curve is FLAT ~31 tok/s from 128 to 245K ctx. Capturing the graph
            # collapses that launch overhead: ~2.0x short ctx, 1.43x at 256K (45 vs 31
            # tok/s). Graph capture works cleanly on the Mamba2 hybrid. See README.
            CUDA_GRAPH=""
            # Patch 114 (2026-11-02) puts this arch on the Mamba radix-cache lists (it was missing, so the strategy knob
            # was ignored and every agentic turn recomputed up to a 4,096-token chunk: 800–1,441 ms at 53K–132K). On the
            # fixed tree, extra_buffer (64-token state grid) vs the HIP no_buffer default, same session: 1-token turn
            # 666 / 1,015 ms -> 144 / 256 ms at 52K / 105K cached, cached tokens = full prefix; needle 5/6 single-message
            # (same miss cell, same output) and 6/6 across a turn on both arms; caps 5/5. MAMBA_CACHE_STRATEGY=no_buffer reverts.
            # Default no_buffer (2026-11-02): cache_hit_consistency.py (hit vs fresh against a fresh-vs-fresh floor) read
            # extra_buffer 11/12 cells worse than the floor with first-token logprob deltas to 4.4 nats (single-turn full hits
            # diverge from the 1st–29th character), no_buffer 6/12 (single-turn hits exact, the agentic follow-up's 22–2,082-token
            # tail re-prefilled on a restored state still moves 0.5–2.75 nats) — benchmarks/quality/cache-hit-consistency-
            # nemotron-omni-*-2026-11-02.json, FINDINGS -> hybrid cache. extra_buffer's turn gain (666 -> 144 ms at 52K) is not
            # worth the worst restored-state class in the fleet. MAMBA_CACHE_STRATEGY=extra_buffer opts in.
            EXTRA_ARGS="${EXTRA_ARGS:-} --mamba-radix-cache-strategy ${MAMBA_CACHE_STRATEGY:-no_buffer}"
            # no_buffer needs checkpoint level 3 on v1.0.0. Below level 3 a running request publishes a state only at
            # its branching point, and no_buffer then keeps one state at the end of prompt plus output, which a turn
            # that drops the reasoning, branches or repeats cannot name: every turn re-read its whole prompt (60 of 60,
            # 4.1 s at 43K). Level 3 publishes a state per 4,096-token prefill chunk: 0 of 60, first token 0.28 to
            # 0.43 s at 43K and 0.69 to 0.80 s at 158K; six concurrent sessions 2,866 to 2,944 s -> 1,082 to 1,201 s
            # summed; cache_hit_consistency.py equal to level 2 cell by cell, decode and VRAM equal, caps 5/5. The 190
            # state slots fill and evict (0 errors). extra_buffer keeps SGLang's level; an EXTRA_ARGS level wins.
            if [[ "${MAMBA_CACHE_STRATEGY:-no_buffer}" == "no_buffer" && "${EXTRA_ARGS:-}" != *--hybrid-cache-checkpoints-level* ]]; then
                EXTRA_ARGS="$EXTRA_ARGS --hybrid-cache-checkpoints-level 3"
            fi
            # Patch 108 fp8 QK dot in extend attention (gate 2026-11-02, same session, default first): cold prefill
            # 15.2–16.7 -> 5.9–6.0 s at 58K and 72–86 -> 32.5 s at 197K; warmed 1-token turn 158 -> 108 ms at 52K and
            # 261 -> 188 ms at 104K; natural needle 5/6 on both arms (same 131K @ 0.9 cell wrong on both), 256K reasoning
            # probe equal (100 % at 32K, 0 % at 143K actual on both), caps 5/5 both. EXTEND_FP8_QK=0 restores the upcast.
            export SGLANG_EXTEND_FP8_QK="${EXTEND_FP8_QK:-1}"
            REASONING="--reasoning-parser nemotron_3"
            TOOL_CALL_PARSER="qwen3_coder"
            ;;
        north-mini)
            # North-Mini-Code-1.0 — Cohere2MoeForCausalLM (cohere2_moe): 128-expert MoE,
            # 49 layers, hidden 2048, hybrid-SWA (window 4096, 1:3 full:sliding). Official
            # FP8 = compressed-tensors float-quantized (~32 GB, zero cast). FP8 is RDNA4's
            # lane (Ampere sm_86 can't FP8; 3090 handed it over). v0.5.15 supplies the
            # model and Cohere parsers natively; patch 062 adds the missing hybrid-SWA
            # classification, and 074/076/078/079/081/082 cover FP8 correctness and
            # the measured gfx1201 performance paths.
            MODEL="${MODEL:-$MODELS_DIR/North-Mini-Code-1.0-fp8}"
            QUANT="compressed-tensors"
            DTYPE="bfloat16"
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"   # hybrid-SWA triton flash (patch 001 SWA path)
            CTX="${_ENV_CTX:-262144}"; MAX_RUNNING="${_ENV_MAX_RUNNING:-8}"
            CHUNKED="${_ENV_CHUNKED:-4096}"; DECODE_STEPS=8; MEM="${_ENV_MEM:-0.85}"
            WATCHDOG=1800
            # Hybrid-SWA KV economics: a large SWA sub-pool is wasted because sliding
            # layers can reach only window=4096. The validated 0.0625 ratio leaves
            # 1.57M full-layer tokens while keeping ample SWA concurrency at 256K.
            EXTRA_ARGS="${EXTRA_ARGS:-} --swa-full-tokens-ratio ${SWA_FULL_TOKENS_RATIO:-0.0625}"
            # Patch 172: a long prefill chunk or agent turn gathers its prefix K from the fp8 cache into a dense bf16
            # scratch once (the fp8 QK dot stays off, #36). Same replies over six boots at 31K and 126K; cold prefill
            # 105.4 -> 48.2 s at 175K and 15.9 -> 9.5 s at 59K, a 2,048 / 8,192-token turn behind 176K 1.42 / 5.21 ->
            # 0.73 / 2.22 s, decode unchanged (#18). EXTEND_BF16_GATHER=0 turns it off.
            export SGLANG_EXTEND_BF16_GATHER="${EXTEND_BF16_GATHER:-k}"
            # Decode graphs up to the slot count, 8 at most (issue #33). Against the one-request graph: pool unchanged,
            # VRAM +63 MiB per card, 2 / 4 / 8 requests 48 / 83 to 96 / 192 -> 121 / 218 / 381 tok/s, one request 68.1 /
            # 64.7 / 62.5 / 56.1 -> 68.0 / 64.5 / 62.3 / 56.1 tok/s at 128 / 7.4K / 52K / 176K input tokens, greedy text
            # identical over four boots. An EXTRA_ARGS --cuda-graph-max-bs-decode N wins.
            [[ "${EXTRA_ARGS:-}" == *--cuda-graph-max-bs-decode* ]] || EXTRA_ARGS="$EXTRA_ARGS --cuda-graph-max-bs-decode $(( MAX_RUNNING < 8 ? MAX_RUNNING : 8 ))"
            # cuda-graph ON (validated 2026-06-11 on cohere2_moe): 128-expert MoE M=1 decode
            # is dispatch-bound; single-bs capture is the conc=1 throughput path.
            # With the v0.5.15 internal fusions the measured curve is 71.1 tok/s
            # short, 60.7 at 29K, 42.3 at 117K, and 33.9 at 219K input tokens.
            CUDA_GRAPH=""
            # Native reasoning parser routes the <|START_THINKING|>..
            # <|END_THINKING|> block to reasoning_content and
            # strips the <|START_TEXT|>..<|END_TEXT|> response wrapper from content
            # (these delimiters are special=False, so skip_special_tokens can't).
            REASONING="--reasoning-parser cohere_command4"
            # Native tool-call parser turns <|START_ACTION|>[..json..]
            # <|END_ACTION|> into structured tool_calls
            # (normalizes Cohere's tool_name->name, drops tool_call_id). Composes
            # with the reasoning parser (which passes the ACTION block through).
            TOOL_CALL_PARSER="cohere_command4"
            ;;
        laguna)
            # Laguna XS.2 — Poolside's 33B-total / 3B-active agentic coding MoE.
            # 40 layers: 10 full-attention + 30 SWA (window 512), 256 routed
            # experts top-8 + one shared expert. The official FP8 checkpoint is
            # compressed-tensors block-FP8 (128x128) with an FP8 KV-cache scheme.
            # Patch 074 exposes the checkpoint's FP8 KV scheme, so auto selects
            # FP8 and its static K/V scales while an explicit env override remains
            # possible. Patches 076–082 add the validated HIP routing, attention,
            # RMSNorm, collective, and fused FP8 cache-write paths.
            MODEL="${MODEL:-${LAGUNA_MODEL:-/data/models/Laguna-XS.2-FP8}}"
            QUANT="compressed-tensors"
            DTYPE="bfloat16"
            KV_DTYPE="${_ENV_KV_DTYPE:-auto}"
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"
            # Native block-FP8 avoids materializing all 80 dense weights to BF16
            # on every token. Completion-token-counted, reverse-confirmed TP2:
            # +48% short and +37% at 220K. Use
            # FP8_GEMM_BACKEND=auto as the rollback to the dequant+BF16 path.
            FP8_GEMM_BACKEND="${FP8_GEMM_BACKEND:-triton}"
            CTX="${_ENV_CTX:-262144}"; MAX_RUNNING="${_ENV_MAX_RUNNING:-8}"
            CHUNKED="${_ENV_CHUNKED:-4096}"; DECODE_STEPS=8; MEM="${_ENV_MEM:-0.85}"
            WATCHDOG=1800
            # FP8 ratio 0.01 yielded 1,009,385 full-layer tokens (+15.3% vs
            # 0.0625) and passed 8-way, >window concurrency. A BF16 override
            # halves the absolute SWA slots, so reserve 0.02 to keep a 4K
            # prefill chunk plus the live 512-token window schedulable.
            local laguna_swa_ratio=0.01
            case "$KV_DTYPE" in
                bf16|bfloat16|fp16|float16) laguna_swa_ratio=0.02 ;;
            esac
            EXTRA_ARGS="${EXTRA_ARGS:-} --swa-full-tokens-ratio ${SWA_FULL_TOKENS_RATIO:-$laguna_swa_ratio}"
            # Decode graphs up to the slot count, 8 at most (issue #33). Against the one-request graph: pool unchanged,
            # VRAM +39 MiB per card, 2 / 4 / 8 requests 41 / 82 / 165 -> 128 / 226 / 383 tok/s (without a graph two
            # overlapping requests decode at 20.6 tok/s each), one request 70.8 / 69.0 / 64.9 / 56.1 -> 70.8 / 68.6 / 64.7 /
            # 56.1 tok/s at 62 / 7.4K / 52K / 177K input tokens, greedy text identical over four boots.
            # An EXTRA_ARGS --cuda-graph-max-bs-decode N wins.
            [[ "${EXTRA_ARGS:-}" == *--cuda-graph-max-bs-decode* ]] || EXTRA_ARGS="$EXTRA_ARGS --cuda-graph-max-bs-decode $(( MAX_RUNNING < 8 ? MAX_RUNNING : 8 ))"
            # R97-J arm A (patch 107, 2026-10-31; widened by patch 110, 2026-11-01): a cache-hit turn whose new
            # suffix is <= 256 tokens (template included) runs its full-attention prefix walk through the
            # split-KV verify kernel in 64-row chunks instead of the serial extend kernel: 1-token turn
            # 371 -> 163 ms at 105K cached, 523 -> 241 ms at 158K (107); 16/64/128-token turns 307/307/335 ->
            # 146/158/187 ms at 94K and 471/473/496 -> 215/229/272 ms at 142K (110). EXTEND_SPLITKV_MAX=0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${EXTEND_SPLITKV_MAX:-256}"
            # The fp8 QK dot (patch 108) stays off here: cold prefill 142 -> 62 s at 198K, but the natural needle grid
            # at 100K to 203K finds 6 of 12 against 9 of 12 with the bf16 upcast, the same on two boots per arm
            # (issue #25). SGLANG_EXTEND_FP8_QK=1 in the environment runs it for a trial.
            CUDA_GRAPH=""
            REASONING="--reasoning-parser poolside_v1"
            TOOL_CALL_PARSER="poolside_v1"
            ;;
        flint)
            # RecursiveSI/flint — 40B-total / 2.5B-active MoE coder: 49 layers (2 dense +
            # 47 MoE, 256 routed experts top-6 sigmoid routing + expert bias + an ungated
            # shared expert), 35 sliding-window (513) + 14 full-attention layers with
            # learned per-head sinks, no RoPE on the full layers, 262K ctx. Served from
            # the local FP8 build (quantize_fp8_manual.py from the BF16 upstream, gate
            # scripts/eval/check_fp8_build.py). Patch 105 ports the vendor kit onto
            # v0.5.22: FlintConfig, the model on layer_boundary, and the `flint`
            # tool-call parser / reasoning parser / grammar backend (optional <think>
            # before every constraint; the model refuses mismatched combinations).
            # FP32 LM head comes from the config (vendor-validated). The card's
            # sampling (T=1.0, top_p 0.95, top_k 20) is in generation_config.json and
            # applies through SGLang's default --sampling-defaults model.
            MODEL="${MODEL:-${FLINT_MODEL:-/data/models/Flint-FP8}}"
            QUANT="compressed-tensors"
            DTYPE="bfloat16"
            # FP8 KV by default (user decision 2026-11-01): +2-8 % decode, 2x pools, natural needle 11/12 vs bf16's
            # 10/12 with one cell swap at the 243K soft edge (benchmarks/profiling/flint-ab-2026-11-01.md).
            # KV_DTYPE=auto restores bf16 KV. NGRAM speculation is null here.
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e4m3}"
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"
            CTX="${_ENV_CTX:-262144}"; MAX_RUNNING="${_ENV_MAX_RUNNING:-8}"
            CHUNKED="${_ENV_CHUNKED:-4096}"; DECODE_STEPS=8; MEM="${_ENV_MEM:-0.85}"
            WATCHDOG=1800
            # 14/49 layers are full attention; the SWA pool only needs the 512-token
            # window plus a prefill chunk. Laguna's BF16-KV ratio as the starting point.
            EXTRA_ARGS="${EXTRA_ARGS:-} --swa-full-tokens-ratio ${SWA_FULL_TOKENS_RATIO:-0.02} --grammar-backend flint"
            # Decode graphs up to the slot count, 8 at most (issue #43). Against the one-request graph: pool unchanged,
            # VRAM +44 MiB per card, 2 / 4 / 8 requests 27 / 55 / 108 -> 85 / 148 / 268 tok/s (without a graph two
            # overlapping requests decode at 13 tok/s each), one request 46.1 / 45.4 / 44.1 / 40.4 -> 45.6 / 44.8 / 43.5 /
            # 40.2 tok/s at 14 / 7.3K / 52K / 176K input tokens, greedy text identical over four boots.
            # An EXTRA_ARGS --cuda-graph-max-bs-decode N wins.
            [[ "${EXTRA_ARGS:-}" == *--cuda-graph-max-bs-decode* ]] || EXTRA_ARGS="$EXTRA_ARGS --cuda-graph-max-bs-decode $(( MAX_RUNNING < 8 ? MAX_RUNNING : 8 ))"
            # Patch 112 (2026-11-02): the split-KV turn route now carries the learned sinks, so the 14 full-attention
            # layers take it (the 35 SWA layers keep the extend kernel). Order-controlled pair, warmed, same session:
            # 1-token agentic turn 237 -> 128 ms at 52K and 443 -> 201 ms at 104K cached (64 / 256-token turns the same),
            # natural-haystack needle 6/6 with identical outputs on both arms, text probes 3/3. EXTEND_SPLITKV_MAX=0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${EXTEND_SPLITKV_MAX:-256}"
            # Patch 108 fp8 QK dot in extend attention (gate 2026-11-02, same session, default first): cold prefill
            # 17.5 -> 10.5 s at 58K and 146 -> 65 s at 197K (-40 % / -55 %), 7.3K unchanged; warmed 1-token turns unchanged
            # (routed); natural needle 5/6 on both arms (same cell runs to the thinking cap), 256K reasoning probe equal on
            # both arms (cell by cell), text probes 3/3. EXTEND_FP8_QK=0 restores the bf16-upcast QK.
            export SGLANG_EXTEND_FP8_QK="${EXTEND_FP8_QK:-1}"
            # FLINT-4b (patch 129): decode-sized tensor-parallel all-reduces run the in-graph one-stage custom
            # all-reduce instead of RCCL; inputs that do not fit its buffer (prefill chunks) stay on RCCL. Same
            # session, two boots per side in both orders: no-spec canonical sweep at 14 / 7.3K / 58K / 197K input
            # 44.2 / 43.5 / 42.2 / 38.3 -> 45.4 / 44.6 / 43.3 / 39.3 tok/s; DFlash2 cycle x0.999-1.002, cold
            # prefill, capabilities, needle and VRAM hold. Measured on the FP8 build.
            # ENABLE_CUSTOM_ALL_REDUCE=0 restores RCCL.
            if [[ "${ENABLE_CUSTOM_ALL_REDUCE:-1}" == "1" ]]; then
                CUSTOM_AR=""
                export SGLANG_USE_1STAGE_ALLREDUCE="${SGLANG_USE_1STAGE_ALLREDUCE:-1}"
            fi
            # RAD-30b (patch 130): the attention-TP sum of the two-rank group stays in BF16 on the wire instead of
            # the FP32 detour, as on qwen38 (two addends: the FP32 sum rounded back is the correctly rounded BF16
            # sum). Greedy output equal to the token on every comparison of eight boots (canonical sweep, forced
            # ladder, six texts at short depth and at 182K, 48 accept-probe documents). Same session, two boots
            # per side in both orders: cold prefill at 7.3K / 58K / 197K input 0.92 / 10.5 / 64.7 -> 0.78 / 9.3 /
            # 60.4 s; no-spec canonical sweep at 14 / 7.3K / 58K / 197K 45.2 / 44.5 / 43.1 / 39.3 -> 45.7 / 45.1 /
            # 43.7 / 39.8 tok/s; DFlash2 cycle x0.998-1.001 at equal accept length; capabilities 3/3, needle 11/12
            # on both sides (same cell), VRAM equal. The decode-only A/B of the model-level opt-out on 2026-11-01
            # read null within its +-2 %: the gain is mostly prefill. SGLANG_HIP_BF16_ATTN_SUM=0 restores the
            # FP32 detour.
            export SGLANG_HIP_BF16_ATTN_SUM="${SGLANG_HIP_BF16_ATTN_SUM:-1}"
            CUDA_GRAPH=""   # dispatch-bound MoE decode: graphs on
            REASONING="--reasoning-parser flint"
            TOOL_CALL_PARSER="flint"
            ;;
        qwen4|qwen4-35b-a3b)
            # Qwen/Qwen4-35B-A3B-FP8 (2026-12-03): 35B-total / 3B-active MoE (256 experts top-8 plus a shared
            # expert), 40 layers = 30 Gated DeltaNet + 10 Qwen Sparse Attention (an indexer picks 2048 keys per
            # query from 4-token block keys), four hyper-connection streams, a 20B n-gram embedding (PLE) at
            # layer 2, a 1-layer MTP head and a 27-layer vision tower. Qwen's block-FP8 checkpoint, served as
            # shipped through SGLang's qwen4_exp model (Qwen4ExpConfig maps the release qwen4_moe names onto it).
            # The ~19 GiB FP8 n-gram table sits in pinned host RAM (--ple-offload-embedding). The repo's tokenizer
            # and processor are remote code: tokenizer-compat/ is a plain fast tokenizer, so remote code stays off.
            MODEL="${MODEL:-/data/models/Qwen4-35B-A3B-FP8}"
            TOKENIZER="--tokenizer-path $MODEL/tokenizer-compat"
            SGLANG_TRUST_REMOTE_CODE=0
            QUANT="fp8"
            DTYPE="bfloat16"
            KV_DTYPE="${_ENV_KV_DTYPE:-auto}"
            CTX="${_ENV_CTX:-262144}"; MAX_RUNNING="${_ENV_MAX_RUNNING:-8}"; CHUNKED="${_ENV_CHUNKED:-8192}"
            DECODE_STEPS=8; MEM="${_ENV_MEM:-0.85}"
            # Compressed QSA forces page_size 64, which needs the extra-buffer mamba strategy.
            # QWEN4_PLE_OFFLOAD=0 keeps each rank's ~9.5 GiB vocabulary shard of the n-gram table in VRAM (needs a short CTX).
            if [[ "${QWEN4_PLE_OFFLOAD:-1}" == "1" ]]; then
                EXTRA_ARGS="${EXTRA_ARGS:-} --ple-offload-embedding --mamba-radix-cache-strategy extra_buffer"
            else
                EXTRA_ARGS="${EXTRA_ARGS:-} --no-ple-offload-embedding --mamba-radix-cache-strategy extra_buffer"
            fi
            # Head-sharded DeltaNet: Qwen4ExpTextConfig sizes the recurrent state per rank (the replicated layout of
            # the Qwen3.5 / 3.8 presets would hand the kernel 32 heads against a 16-head state).
            export SGLANG_RDNA4_DELTANET_TP_SPLIT="${SGLANG_RDNA4_DELTANET_TP_SPLIT:-1}"
            # Decode-row bf16 GEMV (everything but the routed experts is bf16 in this checkpoint; inside the decode graph a
            # hipBLASLt call costs ~40 us whatever its size): 25.4 -> 62.3 tok/s single request, 39.4 -> 15.9 ms per step
            # (wide projections alone: 56.2). lm_head stays on hipBLASLt (the GEMV there read 25 tok/s in the stock graph;
            # SGLANG_RDNA4_BF16_GEMV_LM_HEAD=1 opts in). SGLANG_RDNA4_BF16_GEMV=0 restores hipBLASLt everywhere.
            export SGLANG_RDNA4_BF16_GEMV="${SGLANG_RDNA4_BF16_GEMV:-1}"
            # RCCL, not the custom all-reduce. With the one-stage custom kernel 5 of 11 boots decoded at ~37 ms per step
            # instead of ~16; that was the slow graph state of 8 hardware queues (issue #62), not the all-reduce. At
            # this preset's 4 queues, eight boots in both orders: 0 of 4 slow on each arm, verify cycle 24.50 / 24.83 /
            # 24.96 ms against RCCL's 24.62 / 24.93 / 25.08 at 35 / 7.3K / 52K input tokens (0.4 to 0.5 %), 1 to 8
            # requests equal. Too small for a second all-reduce path. ENABLE_CUSTOM_ALL_REDUCE=1 opts back in.
            if [[ "${ENABLE_CUSTOM_ALL_REDUCE:-0}" == "1" ]]; then
                CUSTOM_AR=""
                export SGLANG_USE_1STAGE_ALLREDUCE="${SGLANG_USE_1STAGE_ALLREDUCE:-1}"
            fi
            export SGLANG_HIP_BF16_ATTN_SUM="${SGLANG_HIP_BF16_ATTN_SUM:-1}"
            # Decode-row hyper-connection mix in two plain launches (no grid barrier, no atomics: deterministic, 29.9 vs
            # 37.3 us at one row) and block-FP8 routed experts as W8A16 in two launches (47 us per layer at one row in
            # place of quant + align + sort + two fused-MoE GEMMs). SGLANG_RDNA4_HC_MIX=0 / SGLANG_RDNA4_FP8_MOE_DECODE=0
            # restore the stock paths.
            export SGLANG_RDNA4_HC_MIX="${SGLANG_RDNA4_HC_MIX:-1}"
            export SGLANG_RDNA4_FP8_MOE_DECODE="${SGLANG_RDNA4_FP8_MOE_DECODE:-1}"
            # n-gram table registered at its exact size (patch 165): PyTorch's pinned allocator rounds each rank's 9.5 GiB
            # shard to 16 GiB; registered, host RAM available at boot reads 29 instead of 16 GiB, same greedy output. It
            # does not change the slow decode state (3 of 6 vs 4 of 6 slow boots).
            export SGLANG_QWEN4_PLE_HOST_REGISTER="${SGLANG_QWEN4_PLE_HOST_REGISTER:-1}"
            # Table on reserved 2 MiB huge pages (patch 167, issue #60): on ordinary pages, compaction or khugepaged moving
            # table pages re-rolls decode between ~15 ms and 34-60 ms a step; hugetlb pages never move (24 forced rounds fast).
            # Needs the pool: scripts/qwen4_hugepages.sh reserve (19.2 GiB of host RAM, release it for other presets).
            if [[ -z "${SGLANG_QWEN4_PLE_HOST_PAGES:-}" && "${QWEN4_PLE_OFFLOAD:-1}" == "1" ]]; then
                if (( $(awk '/HugePages_Free/{print $2}' /proc/meminfo) >= ${QWEN4_HUGEPAGES:-9850} )); then
                    export SGLANG_QWEN4_PLE_HOST_PAGES=hugetlb
                else
                    echo "WARNING: fewer than ${QWEN4_HUGEPAGES:-9850} free 2 MiB huge pages: the n-gram table stays on movable pages and decode can drop to a 2-4x slower state (issue #60). Run scripts/qwen4_hugepages.sh reserve before launching." >&2
                fi
            fi
            # Four HIP hardware queues (the runtime default), not the fleet's 8: with 8, each captured decode graph lands
            # at random in a state ~20 ms a step slower and flips between them (21 of 99 batch-size cells slow over three
            # boots, the one-request graph included; 0 of 99 with 4 and 0 of 66 with 1, same fast-state speed).
            export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-4}"
            # ROCm runtime host memory from GTT instead of userptr: the kernel migrates the runtime's ~1 GiB of shared
            # anonymous memory (compaction), and every move evicts the compute queues (issue #64; the GPU resets
            # filed there turned out to follow a silent stall, which this setting is not shown to prevent). 0 = no
            # registered host memory: 0 queue evictions in 6 boots against 19 to 176 in 6 boots with the default,
            # same decode speed, +2 GiB GTT on the first card.
            export HSA_USERPTR_FOR_PAGED_MEM="${HSA_USERPTR_FOR_PAGED_MEM:-0}"
            # Split-K packed sparse decode (patch 166, 64-token slices): at TP=2 the chunk-prefill kernel runs one CTA per
            # QSA layer for one request; 79.6 -> 17.4 us a layer at 2048 selected tokens, -0.2 ms a decode step at 8K / 64K.
            export SGLANG_QSA_SPLITK_DECODE="${SGLANG_QSA_SPLITK_DECODE:-1}"
            # Speculative decoding: QWEN4_SPEC=mtp (default: the in-checkpoint MTP head through NEXTN, top-k 1, rejection
            # sampling; QWEN4_MTP_STEPS draft steps, 1 to 3, verify steps + 1 tokens), dflash
            # (RadixArk/Qwen4-35B-A3B-Dflash2: block 8, block verification) or 0 (none). 2 steps: one stream reads 91 tok/s
            # against 86 at 1 step and 82 at the cookbook's 3 (24.7 ms a cycle for 2.35 accepted tokens on agent turns); 1
            # step leads from 6 streams up (all on the first head). The release replaced its MTP head on Dec 7 (commit
            # aeea6b31, shards 31 to 33, only mtp.* tensors; issue 78), so a copy fetched earlier drafts with the first
            # head. On 40 recorded omp turns at 2 steps the Dec 7 head accepts 2.53 against 2.36 tokens a cycle at the
            # same cycle time, 1 to 5 % more tok/s a request at 1 to 8 requests; at 3 steps it ties 2 under load.
            # v1.0.0's QSA verifies at most 4 draft tokens (one compress group in the
            # index-key ring), so the block-8 DFlash2 needs QWEN4_DFLASH_BLOCK=4 to boot.
            case "${QWEN4_SPEC:-mtp}" in
                mtp) case "${QWEN4_MTP_STEPS:=2}" in 1|2|3) ;; *) echo "ERROR: QWEN4_MTP_STEPS must be 1, 2 or 3" >&2; exit 2 ;; esac
                     EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm NEXTN --speculative-num-steps $QWEN4_MTP_STEPS --speculative-eagle-topk 1 --speculative-num-draft-tokens $((QWEN4_MTP_STEPS + 1))" ;;
                dflash) EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm DFLASH --speculative-draft-model-path ${QWEN4_DRAFT:-/data/models/Qwen4-35B-A3B-Dflash2} --speculative-dflash-block-size ${QWEN4_DFLASH_BLOCK:-8} --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification" ;;
                0) ;;
                *) echo "ERROR: QWEN4_SPEC must be mtp, dflash or 0" >&2; exit 2 ;;
            esac
            # Session cache. SGLang's split gives half of the cache memory to recurrent-state slots (60 with the draft, 120
            # without), which sit mostly unused, and a session keeps one saved state: once six agent sessions outgrow the
            # 334K-token pool a session between two requests loses it and re-reads its whole prompt (36 SWE-bench sessions
            # at 6 shards: 98 whole-prompt re-reads, 3,918 s of first-token waits). Five state slots per request slot plus
            # two (QWEN4_STATE_SLOTS; the server needs five per running request) leave a 425K pool at six request slots.
            # A checkpoint at every prefill chunk and request end (level 3) with cost-based state eviction keeps a state
            # for more idle sessions: recorded agent sessions replayed at equal load, both boot orders, take 10 % (thinking
            # off) and 19 % (thinking) less summed session time with a third to a half of the re-read tokens. Live lanes
            # that had seemed to show the opposite had not met the same load.
            # QWEN4_CACHE_SPLIT=0 restores SGLang's split and policy; above 8 request slots SGLang's split stays.
            if [[ "${QWEN4_CACHE_SPLIT:-1}" == "1" ]]; then
                if (( MAX_RUNNING <= 8 )) && [[ "${EXTRA_ARGS:-}" != *--max-mamba-cache-size* ]]; then
                    MAMBA_CACHE="--max-mamba-cache-size ${QWEN4_STATE_SLOTS:-$((5 * MAX_RUNNING + 2))}"
                fi
                [[ "${EXTRA_ARGS:-}" == *--radix-eviction-policy* ]] || EXTRA_ARGS="${EXTRA_ARGS:-} --radix-eviction-policy state_cost"
                [[ "${EXTRA_ARGS:-}" == *--hybrid-cache-checkpoints-level* ]] || EXTRA_ARGS="${EXTRA_ARGS:-} --hybrid-cache-checkpoints-level 3"
            fi
            # qwen4 reasoning parser (Qwen3 detector, reasoning forced unless the effort is off, special tokens kept:
            # </think> and <tool_call> are special) and the qwen3_coder XML tool format Qwen4's template renders.
            REASONING="--reasoning-parser qwen4"
            TOOL_CALL_PARSER="qwen3_coder"
            WARMUP="--skip-server-warmup"
            OVERLAP=""
            CUDA_GRAPH=""
            WATCHDOG=1800
            ;;
        nano|mistral5-nano)
            # mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano): 95B-total / 7B-active hybrid of 44 blocks
            # (28 shortcut-MoE with 512 experts top 10, 12 linear-attention, 4 MLP) over three wide-residual BF16
            # streams, sparse attention behind an index scorer, a Pixtral vision tower and an MTP layer. Served from
            # the Mistral-native checkpoint (params.json, tekken.json; packed MXFP4 experts) at TP=2 through patch 014
            # (mistral5-nano).
            # The model sets its own launch defaults when a flag is absent (quantization mistral5_mx, Triton experts,
            # FP32 LM head, page size 64); the attention backend is named here because the launcher always passes one.
            # Default: no MTP, 262K context beside image input, FP8 KV, memory fraction 0.95 (270K-token pool), one
            # running request, decode graph. The vision tower stays in host memory and is copied to the cards one
            # unit at a time per image (SGLANG_MISTRAL5_VISION_STREAM=1): resident, it does not fit beside the pool.
            # NANO_MTP=1: MTP at 3 draft steps with decode and verify graphs beside images, memory fraction 0.955: a
            # pool of 143K tokens or more. Faster up to that depth.
            MODEL="${MODEL:-/data/models/NemoChonk-Nano-95B-A7B-Preview}"
            TOKENIZER="--tokenizer-mode mistral"
            SGLANG_TRUST_REMOTE_CODE=0
            QUANT=""
            DTYPE="auto"
            ATTN_BACKEND="sparse_mqa"   # hard-set: the launcher default is already "triton" when presets run
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e4m3}"
            CTX="${_ENV_CTX:-262144}"; MAX_RUNNING="${_ENV_MAX_RUNNING:-1}"
            DECODE_STEPS=1
            # 24 recurrent-state slots: enough for one running request and its cached turns; more shrink the pool.
            MAMBA_CACHE="--max-mamba-cache-size ${NANO_STATE_SLOTS:-24}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --served-model-name ${NANO_SERVED_NAME:-nemochonk-nano} --max-total-tokens ${NANO_POOL_TOKENS:-270336} --mamba-radix-cache-strategy extra_buffer"
            # The model card asks for an explicit reasoning effort (low, high or max). Requests that name none get
            # this one; the card's sampling (temperature 1.0, top_p 1.0, min_p 0.005) is the port's server default.
            [[ "${EXTRA_ARGS:-}" == *--default-chat-template-kwargs* ]] || EXTRA_ARGS="$EXTRA_ARGS --default-chat-template-kwargs {\"reasoning_effort\":\"${NANO_EFFORT:-high}\"}"
            if [[ "${NANO_MTP:-0}" == "1" ]]; then
                # MTP (3 draft steps) beside images: the pool the memory fraction leaves is 143K to 161K tokens from
                # boot to boot, and an image request fits beside it (six rounds of screenshot questions at 147K prompt tokens). SGLang refuses min_p with
                # a draft, and the card's default sampling carries min_p 0.005, so this mode serves the OpenAI
                # defaults instead (temperature 1.0, top_p 1.0, no min_p).
                MEM="${_ENV_MEM:-0.955}"
                # The larger chunk and the Triton linear-attention kernels below are not measured beside a draft.
                CHUNKED="${_ENV_CHUNKED:-1024}"
                EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm NEXTN --speculative-num-steps ${NANO_MTP_STEPS:-3} --speculative-eagle-topk 1 --speculative-num-draft-tokens $(( ${NANO_MTP_STEPS:-3} + 1 ))"
                [[ "${EXTRA_ARGS:-}" == *--sampling-defaults* ]] || EXTRA_ARGS="$EXTRA_ARGS --sampling-defaults openai"
            else
                MEM="${_ENV_MEM:-0.95}"
                # Prefill chunks of 2,048 tokens: cold prefill +5..9 %, decode equal. The linear-attention blocks on the
                # fused Triton kernels: decode +7 %, cold prefill +10..14 %; tokens can differ from the FLA kernels
                # (SGLANG_GDP_ROCM_KERNELS=fla restores them).
                CHUNKED="${_ENV_CHUNKED:-2048}"
                export SGLANG_GDP_ROCM_KERNELS="${SGLANG_GDP_ROCM_KERNELS:-triton}"
            fi
            export SGLANG_MISTRAL5_TEXT_ONLY="${SGLANG_MISTRAL5_TEXT_ONLY:-0}"
            export SGLANG_MISTRAL5_VISION_STREAM="${SGLANG_MISTRAL5_VISION_STREAM:-1}"
            # The tower's attention and FFN transients, 64 MB each: unbounded, a page image of 1,540 px leaves a card
            # with 110 MiB, and a request with a dozen of them hung it.
            export SGLANG_PIXTRAL_ATTN_BUDGET_MB="${SGLANG_PIXTRAL_ATTN_BUDGET_MB:-64}"
            export SGLANG_PIXTRAL_FFN_BUDGET_MB="${SGLANG_PIXTRAL_FFN_BUDGET_MB:-64}"
            [[ "${EXTRA_ARGS:-}" == *--image-processor-backend* ]] || EXTRA_ARGS="$EXTRA_ARGS --image-processor-backend pil"
            # Wide-residual block kernels: write, clamped ReLU2 and the expert epilogue are bit-equal to their PyTorch
            # chains; the read runs on the matrix instruction and is bit-equal to the BF16 matmul it replaces (a
            # startup check turns it off otherwise): decode +6 %, cold prefill +43..46 %, identical tokens.
            export SGLANG_SHORTCUT_FUSED_BLOCK_OPS="${SGLANG_SHORTCUT_FUSED_BLOCK_OPS:-1}"
            export SGLANG_SHORTCUT_FUSED_READ="${SGLANG_SHORTCUT_FUSED_READ:-1}"
            # The 102 reductions per forward pass on the peer-to-peer kernel instead of RCCL: identical tokens and
            # logprobs, decode +3..4 %. ENABLE_CUSTOM_ALL_REDUCE=0 restores RCCL.
            if [[ "${ENABLE_CUSTOM_ALL_REDUCE:-1}" == "1" ]]; then
                CUSTOM_AR=""
                export SGLANG_USE_1STAGE_ALLREDUCE="${SGLANG_USE_1STAGE_ALLREDUCE:-1}"
            fi
            # The MoE router in one launch: ids and scores bit-equal to the stable sort, decode +3 %.
            export SGLANG_SHORTCUT_ROUTER_KERNEL="${SGLANG_SHORTCUT_ROUTER_KERNEL:-1}"
            # Batches of up to 4 tokens run the routed experts one route per program row: decode +4.5 %. It adds the
            # same products in another order, so tokens can differ from the tiled GEMM (0 restores it).
            export SGLANG_MISTRAL5_EXPERT_GEMV_ROWS="${SGLANG_MISTRAL5_EXPERT_GEMV_ROWS:-4}"
            # Four HIP hardware queues, as for qwen4: with 8 a captured decode graph can land in a slower state.
            export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-4}"
            REASONING="--reasoning-parser mistral"
            TOOL_CALL_PARSER="mistral"
            WARMUP=""
            OVERLAP=""
            CUDA_GRAPH="--disable-prefill-cuda-graph --cuda-graph-max-bs-decode 1"
            WATCHDOG=1800
            ;;
        inkling2|inkling2-mini)
            # thinkingmachines/Inkling-2-Mini — 26.4B-total / 3.4B-active looped MoE (24 layers, the
            # 6..17 core runs 3 passes = 48 layer visits; 128 experts top-8 sigmoid routing), local
            # (1024 window) + global attention with a hidden-state relative bias and per-token sinks,
            # short convolutions, attention residuals, image input, 1M ctx. First-party QAT checkpoint
            # (experts NVFP4 on layers 0-19, MXFP8 on 20-23, the rest BF16; no BF16 release exists),
            # served as shipped. Patches 133-135: per-token sinks in the Triton attention kernels, the
            # RDNA4 Inkling 2 kernels (fused attention residuals, loop message gates, prologue, router,
            # multi-input GEMV, packed-expert GEMV/GEMM) and the model port (transformers semantics,
            # expert activations BF16). Checked against the transformers 5.24 reference on the CPU;
            # natural needle 9/9 to 223K, capabilities 4/4 (no video in the checkpoint).
            # That port is the v1.0.0 series (former patches 133-153, 174) and is not carried on v1.0.1, which ships
            # its own Inkling 2 model. On these cards upstream's model decodes at 63 / 55 / 42 tok/s at 27 / 35K / 140K
            # input tokens with decode graphs (capabilities 4/4 with --enable-multimodal) against 127 / 114 for the
            # port, and has no DSpark tiering or LoopCD. The preset therefore serves from the v1.0.0 tree unless the
            # caller names a tree or an environment; INKLING2_TREE=current serves upstream's model from the default tree.
            if [[ "${INKLING2_TREE:-v100}" == "v100" && -z "$_ENV_ENV_NAME" && -z "$_ENV_SGLANG_DIR" ]]; then
                ENV_NAME="sglang-triton36-v100"; SGLANG_DIR="/data/sgl-v100"
                echo "[launch] inkling2: serving this repository's Inkling 2 port from $SGLANG_DIR ($ENV_NAME)"
            fi
            MODEL="${MODEL:-/data/models/Inkling-2-Mini}"
            QUANT=""            # the model reads hf_quant_config.json itself
            DTYPE="bfloat16"
            KV_DTYPE="${_ENV_KV_DTYPE:-auto}"
            ATTN_BACKEND="${ATTN_BACKEND:-triton}"
            CTX="${_ENV_CTX:-262144}"; MAX_RUNNING="${_ENV_MAX_RUNNING:-4}"
            CHUNKED="${_ENV_CHUNKED:-4096}"; DECODE_STEPS=8; MEM="${_ENV_MEM:-0.85}"
            WATCHDOG=1800
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal"
            [[ "${EXTRA_ARGS:-}" == *--cuda-graph-max-bs-decode* ]] || EXTRA_ARGS="$EXTRA_ARGS --cuda-graph-max-bs-decode 4"
            # Level-3 checkpoints at up to 4 request slots: every recurrent-state checkpoint of a cached path is kept
            # instead of the newest one. On SGLang's level 2 a turn that hit the cached state and then wrote a long
            # answer lost that state for the next turn that branches before it: every second turn re-read its whole
            # prefix (19 s at 51K, 98 s at 188K). Level 3: no re-read, same greedy text, decode speed and VRAM, 69 of
            # 257 state slots at most. Above 4 slots level 2 stays: at 32 slots with the stripped thinking cache it
            # shows no such re-read, and level 3 took 8 % more summed session time over twelve sessions.
            # EXTRA_ARGS="--hybrid-cache-checkpoints-level N" sets either level at any slot count.
            if (( MAX_RUNNING <= 4 )) && [[ "${EXTRA_ARGS:-}" != *--hybrid-cache-checkpoints-level* ]]; then
                EXTRA_ARGS="$EXTRA_ARGS --hybrid-cache-checkpoints-level 3"
            fi
            # Decode all-reduces (96 per token) on the in-graph one-stage custom all-reduce (patch 129):
            # 65.9 -> 67.2 tok/s, same output. ENABLE_CUSTOM_ALL_REDUCE=0 restores RCCL.
            if [[ "${ENABLE_CUSTOM_ALL_REDUCE:-1}" == "1" ]]; then
                CUSTOM_AR=""
                export SGLANG_USE_1STAGE_ALLREDUCE="${SGLANG_USE_1STAGE_ALLREDUCE:-1}"
            fi
            CUDA_GRAPH=""   # dispatch-bound looped MoE decode: graphs on
            # DSpark speculative decoding (patches 143-145, the default since 2026-11-28; INKLING_SPEC=0 serves plain):
            # production at 32 slots (start.sh): 1 / 4 / 8 / 16 / 32 concurrent requests 79.9 / 226.9 / 372.3 / 563.1 /
            # 829.8 tok/s total plain -> 123.0 / 225.5 / 275.3 / 341.0 / 468.0 with DSpark, KV pool 437,562 -> 359,770
            # tokens: faster up to ~4 concurrent, slower beyond (the owner's choice for the gateway). It drafts with
            # intuit/Inkling-2-Mini-dspark (rev 826a1be, the 3090's default too; the checkpoint's bundled mtp.safetensors has
            # the same architecture and accepts 8.4 % fewer tokens per verify on the paired probe, 2.946 -> 2.717 over 24
            # prompts: INKLING_DRAFT=$MODEL). The verify's global layers and the draft's block pass run the grouped
            # rel-bias split-KV kernel ported from the 3090 (patch 145), the verify's windowed layers the decode rows
            # (patch 144). Single request at 4 slots: 80.5 / 76.3 / 67.8 / 51.9 -> 126.7 / 120.6 / 104.5 / 70.5 tok/s at
            # 27 / 8.8K / 70K / 237K input (1.36-1.58x); capabilities 4/4 as without it, T=1 token distributions match.
            if [[ "${INKLING_SPEC:-1}" == "1" ]]; then
                EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm DSPARK --speculative-draft-model-path ${INKLING_DRAFT:-/data/models/Inkling-2-Mini-dspark}"
                export SGLANG_RDNA4_VERIFY_AS_DECODE="${VERIFY_AS_DECODE:-1}"
                export SGLANG_RDNA4_INKLING_REL_BIAS_VERIFY="${INKLING_REL_BIAS_VERIFY:-1}"
                # Patch 146 no-draft tier (default on): batches of 5+ requests verify the bonus token only, a
                # plain decode step that keeps the draft context current; total tok/s at 8 / 16 / 32 requests
                # 253.9 / 353.9 / 465.8 -> 345.5 / 540.4 / 791.8 with patch 147 (plain 369.5 / 578.4 / 830.2), single request
                # unchanged. INKLING_ADAPTIVE=0 drafts at every batch size; any other value than 0 / 1 is passed
                # through as the adaptive config (JSON or path), e.g. the patch 148 cost policy for 1-4 requests:
                # {"1":{"candidate_steps":[3,5,7],"policy":"cost","row_cost":0.05,"ema_alpha":0.05,
                #  "switch_margin":0.05},"5":{"candidate_steps":[0]}} (opt-in: +5 % prose at T=1, not significant).
                case "${INKLING_ADAPTIVE:-1}" in
                    0) ;;
                    1) export SGLANG_RDNA4_DSPARK_ADAPTIVE='{"1":{"candidate_steps":[7]},"5":{"candidate_steps":[0]}}' ;;
                    *) export SGLANG_RDNA4_DSPARK_ADAPTIVE="$INKLING_ADAPTIVE" ;;
                esac
            fi
            # LoopCD-Logits contrastive decoding (patch 149, opt-in: INKLING_LOOPCD=1; arXiv:2610.02185): answer
            # and tool-call rows are steered away from the first loop pass. Six
            # extra layer visits per token: decode 0.84-0.86x, cold prefill 1.11x, KV pool 359,770 -> 323,640
            # tokens at 32 slots. ARC-Challenge and HumanEval did not move. Strength and thinking rows:
            # SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH (0.5), SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING=1.
            export SGLANG_RDNA4_INKLING_LOOPCD="${INKLING_LOOPCD:-${SGLANG_RDNA4_INKLING_LOOPCD:-0}}"
            # Patch 150, with it: INKLING_LOOPCD_LAZY=1 puts the reference visits of thinking blocks off until a
            # guided row needs them (1 to 4 requests): thinking rows 0.96x of stock instead of 0.86x.
            export SGLANG_RDNA4_INKLING_LOOPCD_LAZY="${INKLING_LOOPCD_LAZY:-${SGLANG_RDNA4_INKLING_LOOPCD_LAZY:-0}}"
            # Thinking rows are guided by default in logit mode (INKLING_LOOPCD_GUIDE_THINKING=0 excludes them):
            # on 96 paired SWE-bench Lite instances that setting resolved 57 against stock's 60 (not
            # significant) in 0.66x the session time, 30 % less thinking per turn and 35 % fewer turns; with
            # thinking rows excluded sessions ran 1.5x longer than stock. Lazy mode needs them excluded, and
            # hidden mode keeps its measured default (excluded).
            if [ "$SGLANG_RDNA4_INKLING_LOOPCD_LAZY" = 1 ] || [ "${SGLANG_RDNA4_INKLING_LOOPCD_MODE:-logits}" = hidden ]; then _lcd_guide=0; else _lcd_guide=1; fi
            export SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING="${INKLING_LOOPCD_GUIDE_THINKING:-${SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING:-$_lcd_guide}}"
            # Patch 153, read by the server directly: SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden contrasts the loop
            # state ahead of the coda (strength 0.25 fixed; no reference visits, stock KV pool, stock decode
            # cycle and prefill; not with LAZY), SGLANG_RDNA4_INKLING_LOOPCD_ADAPTIVE=0 fixes the logit-mode
            # strength, SGLANG_RDNA4_INKLING_LOOPCD_ALPHA=0.1 adds the plausibility cutoff. A request sets its
            # own logit-mode strength with "custom_params": {"loopcd_strength": 0.3} (0 = stock output).
            REASONING="--reasoning-parser inkling"
            TOOL_CALL_PARSER="inkling2"
            ;;
        *)
            echo "Unknown model: $1"
            echo "Run with -h for available models."
            exit 1
            ;;
    esac
}

# --- Parse arguments (saved for post-preset override) ---
PRESET=""
CLI_CTX="" CLI_PORT="" CLI_MEM="" CLI_MAX_RUNNING="" CLI_DECODE_STEPS="" CLI_CHUNKED="" CLI_WATCHDOG=""
WANT_SPEC=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            head -23 "$0" | tail -22
            exit 0
            ;;
        --context-length) CLI_CTX="$2"; shift 2 ;;
        --port) CLI_PORT="$2"; shift 2 ;;
        --mem-fraction) CLI_MEM="$2"; shift 2 ;;
        --max-running) CLI_MAX_RUNNING="$2"; shift 2 ;;
        --decode-steps) CLI_DECODE_STEPS="$2"; shift 2 ;;
        --chunked-prefill) CLI_CHUNKED="$2"; shift 2 ;;
        --watchdog) CLI_WATCHDOG="$2"; shift 2 ;;
        --spec) WANT_SPEC=1; shift ;;
        -*)
            echo "Unknown option: $1"; exit 1 ;;
        *)
            if [[ -z "$PRESET" ]]; then
                PRESET="$1"; shift
            else
                echo "Unexpected argument: $1"; exit 1
            fi
            ;;
    esac
done

if [[ -z "$PRESET" ]]; then
    echo "Usage: $0 <model> [options]"
    echo "Run with -h for available models."
    exit 1
fi

apply_preset "$PRESET"
# The caller's values also win over a preset that sets these outright; the command-line flags below win over both.
[[ -n "$_ENV_CTX" ]] && CTX="$_ENV_CTX"
[[ -n "$_ENV_MEM" ]] && MEM="$_ENV_MEM"
[[ -n "$_ENV_CHUNKED" ]] && CHUNKED="$_ENV_CHUNKED"
[[ -n "$_ENV_MAX_RUNNING" ]] && MAX_RUNNING="$_ENV_MAX_RUNNING"
[[ -n "$_ENV_DECODE_STEPS" ]] && DECODE_STEPS="$_ENV_DECODE_STEPS"

# FP8 / compressed-tensors auto-detect (global, post-preset): the model's own
# config is the source of truth for quant method. llmcompressor FP8_DYNAMIC writes
# `quant_method: compressed-tensors` (format float-quantized) — so an FP8 variant of
# any int4 preset (coder-30b moe_wna16, qwen35/qwen3vl-32b/gemma4-31b awq) must serve
# via the CT loader, not the AWQ path. Lets `MODEL=<fp8-dir> launch.sh <preset>` work
# for every preset while keeping all the proven per-model flags (parsers/decode-steps/
# mamba-cache). Native-AWQ dirs have no quant_method here, so they keep their int4 QUANT.
if [[ -f "$MODEL/config.json" ]] && \
   grep -q '"quant_method": *"compressed-tensors"' "$MODEL/config.json" 2>/dev/null && \
   [[ "$QUANT" != "compressed-tensors" ]]; then
    echo "[launch] FP8/CT detected in config.json — overriding QUANT '$QUANT' → compressed-tensors"
    QUANT="compressed-tensors"
fi

# Dense Qwen3.5/3.6 DeltaNet-VL FP8 at long context: after patch 045 the model
# boots full 256K (20.82 GB/card, KV pool 408K @mem0.90), but the FP8 fallback
# GEMM's per-prefill-chunk transient (BF16 output*scale) OOMs at the default
# chunked-prefill 8192 when 256K KV leaves only ~3 GB free. chunked-prefill 2048
# shrinks the per-chunk transient → true 256K prefill fits (validated 245760-tok
# prefill @mem0.90, 9.3 tok/s, coherent). Scoped to the dense qwen3_5 family —
# A3B-MoE FP8 (coder-30b/qwen36-moe) has ample KV headroom and keeps 8192. A
# CLI --chunked-prefill still overrides (applied just below).
if [[ "$QUANT" == "compressed-tensors" ]] && (( CHUNKED > 2048 )) && { \
     [[ "$PRESET" == "qwen36-27b" || "$PRESET" == "qwen35" ]] || \
     { [[ "$PRESET" == "qwen36-moe" ]] && [[ "$EXTRA_ARGS" == *speculative* ]]; }; }; then
    # Dense qwen3_5 FP8 (27B): the fallback-GEMM prefill transient OOMs at 256K.
    # qwen36-moe (35B-A3B) FP8 no-spec is fine at 8192, but FP8 + DFlash spec-decode
    # adds draft+verify prefill activations that OOM at 256K unless chunked small —
    # validated: cp2048 @mem0.85 serves a 253K-tok prefill, ~45 tok/s, accept ~3.9.
    echo "[launch] FP8 ($PRESET${EXTRA_ARGS:+ +spec}) → chunked-prefill 2048 (avoids the 256K prefill-transient OOM)"
    CHUNKED=2048
fi

# CLI flags override preset values
[[ -n "$CLI_CTX" ]] && CTX="$CLI_CTX"
[[ -n "$CLI_PORT" ]] && PORT="$CLI_PORT"
[[ -n "$CLI_MEM" ]] && MEM="$CLI_MEM"
[[ -n "$CLI_MAX_RUNNING" ]] && MAX_RUNNING="$CLI_MAX_RUNNING"
[[ -n "$CLI_DECODE_STEPS" ]] && DECODE_STEPS="$CLI_DECODE_STEPS"
[[ -n "$CLI_CHUNKED" ]] && CHUNKED="$CLI_CHUNKED"
[[ -n "$CLI_WATCHDOG" ]] && WATCHDOG="$CLI_WATCHDOG"

# qwen38 at 2 to 4 request slots (--max-running N, issue #69): five recurrent-state slots per request slot plus two
# and decode graphs to N. On the default 8 state slots the server runs one request at a time whatever N says (it
# needs five per running request). Measured on the DSpark default: token pool 428,579 / 382,047 / 331,935 / 281,823
# at 1 / 2 / 3 / 4 slots against the 262,144 context, capabilities 5/5 at each, one request 57.8 / 66.1 / 59.5 tok/s
# at 24 / 7.3K / 52K input tokens at 1 slot and 58.3 / 66.7 / 60.0 at 3. Six recorded agent sessions replayed three
# at a time from an empty cache: summed session time 2,283 s at 1 slot against 1,867 and 1,853 s at 3, median
# first-token wait 1.73 against 0.36 s. Level-3 checkpoints with cost-based eviction were slower on the same replay
# (2,094 and 1,944 s, three whole-prompt re-reads in one boot) and are not set. Above 4 slots nothing changes (at about
# 50K tokens a slot a fifth would leave the pool below the context). An EXTRA_ARGS --max-mamba-cache-size or --cuda-graph-max-bs-decode wins.
if [[ "$PRESET" == "qwen38" ]] && (( MAX_RUNNING >= 2 && MAX_RUNNING <= 4 )); then
    [[ "${EXTRA_ARGS:-}" == *--max-mamba-cache-size* ]] || MAMBA_CACHE="--max-mamba-cache-size $((5 * MAX_RUNNING + 2))"
    [[ -n "${_Q38_GRAPH_BS_PRESET:-}" ]] && EXTRA_ARGS="${EXTRA_ARGS/--cuda-graph-max-bs-decode 1/--cuda-graph-max-bs-decode $MAX_RUNNING}"
fi
# qwen36-moe at 2 to 4 request slots (issue #69): the same state-slot rule. The preset's default declares 8 request
# slots on 8 state slots, which the server caps to one running request, and so did --max-running 3 without this.
# FP8 build, six recorded agent sessions replayed three at a time from an empty cache: summed session time 5,442 and
# 5,185 s as shipped against 3,248 / 3,145 / 3,120 s at 3 slots and 17 state slots, median first-token wait 4.9 and
# 4.6 s against 0.21 to 0.22 s, 98.9 % of prompt tokens from the cache in both, one request 40.0 / 39.5 / 38.6 tok/s
# at 24 / 7.3K / 52K input tokens in both. Token pool 1,488,223 / 1,425,343 / 1,362,463 at 2 / 3 / 4 slots (1,538,527
# as shipped). A fourth three-slot boot lost its replay to a GPU stall of the kind tracked in issue #64.
if [[ "$PRESET" == "qwen36-moe" ]] && (( MAX_RUNNING >= 2 && MAX_RUNNING <= 4 )); then
    [[ "${EXTRA_ARGS:-}" == *--max-mamba-cache-size* ]] || MAMBA_CACHE="--max-mamba-cache-size $((5 * MAX_RUNNING + 2))"
fi

# --- Spec-decode (--spec): validated SHORT/MID-ctx (≤64K) speculative lane -----
# Wires the preset's known draft + the split-KV tree-verify kernel (patch 065,
# SGLANG_TREE_VERIFY_SPLITKV=1: ~12.8× faster verify @≤64K). HARD ≤64K guard:
# spec COLLAPSES at true 256K (draft acceptance craters + the draft attends the
# full KV every micro-step) — at 244K Coder-30B EAGLE3 is 0.8 tok/s vs no-spec
# 12.3, i.e. net-NEGATIVE. NO-SPEC is the 256K path. See README "Spec-decode:
# where we are". Force at-depth (for testing only) with SPEC_ALLOW_DEEP=1.
# Tunables: SPEC_NUM_STEPS / SPEC_EAGLE_TOPK / SPEC_NUM_DRAFT.
if [[ -n "$WANT_SPEC" ]]; then
    case "$PRESET" in
        coder-30b|coder-30b-ream|coder-30b-reap|coder-reap-25b)
            # EAGLE3 draft transfers across the Coder-30B-A3B family (base + REAM/REAP).
            SPEC_DRAFT="${SPEC_DRAFT:-$HOME/AI/models/EAGLE3-Coder-30B-A3B}"
            SPEC_ALGO="EAGLE3" ;;
        *)
            echo "[launch] --spec: no validated draft for preset '$PRESET'." >&2
            echo "         Validated net-positive lane: coder-30b / coder-30b-ream / coder-30b-reap / coder-reap-25b (EAGLE3)." >&2
            echo "         (qwen36-moe DFlash is net-neutral; dense/DeltaNet/VL/Mamba have no working draft — see benchmarks/specdecode.json.)" >&2
            exit 1 ;;
    esac
    [[ -f "$SPEC_DRAFT/config.json" ]] || { echo "[launch] --spec: draft model not found at $SPEC_DRAFT" >&2; exit 1; }
    if (( CTX > 65536 )); then
        if [[ -z "${SPEC_ALLOW_DEEP:-}" ]]; then
            echo "[launch] --spec REFUSED at context $CTX (>64K): spec-decode COLLAPSES at depth." >&2
            echo "         Coder-30B EAGLE3 = 0.8 tok/s @244K vs no-spec 12.3 (net-NEGATIVE). No-spec is the 256K path." >&2
            echo "         Re-run with --context-length 65536 (or smaller), or SPEC_ALLOW_DEEP=1 to force (testing only)." >&2
            exit 1
        fi
        echo "[launch] ⚠ --spec at $CTX >64K (SPEC_ALLOW_DEEP set): EXPECT net-negative vs no-spec — testing only."
    fi
    # --speculative-draft-model-quantization unquant is REQUIRED: the EAGLE3 draft is an
    # unquantized 361 MB BF16 Llama; without it SGLang inherits the target's moe_wna16 quant
    # → "Cannot find the config file for moe_wna16" at eagle_worker init.
    # --speculative-attention-mode decode is REQUIRED: TP2 DEADLOCKS in the default prefill mode.
    SPEC_ARGS="--speculative-algorithm $SPEC_ALGO --speculative-draft-model-path $SPEC_DRAFT --speculative-draft-model-quantization unquant --speculative-num-steps ${SPEC_NUM_STEPS:-6} --speculative-eagle-topk ${SPEC_EAGLE_TOPK:-16} --speculative-num-draft-tokens ${SPEC_NUM_DRAFT:-32} --speculative-attention-mode decode"
    EXTRA_ARGS="${EXTRA_ARGS:+$EXTRA_ARGS }$SPEC_ARGS"
    export SGLANG_TREE_VERIFY_SPLITKV=1
    echo "[launch] --spec: $SPEC_ALGO draft=$SPEC_DRAFT + split-KV verify (SGLANG_TREE_VERIFY_SPLITKV=1) · ctx $CTX (≤64K spec lane)"
fi

# Resolve security policy before activating an environment or loading model
# metadata. The OCI image sets SGLANG_SECURE_LAUNCH=1; bare-metal behavior stays
# compatible unless an operator opts into this policy.
case "$SGLANG_SECURE_LAUNCH" in
    0|1) ;;
    *) echo "ERROR: SGLANG_SECURE_LAUNCH must be 0 or 1" >&2; exit 2 ;;
esac

apply_extra_env() {
    local assignment name
    local -a assignments=()
    [[ -z "$EXTRA_ENV" ]] && return 0
    read -r -a assignments <<< "$EXTRA_ENV"
    for assignment in "${assignments[@]}"; do
        if [[ ! "$assignment" =~ ^[A-Za-z_][A-Za-z0-9_]*=.*$ ]]; then
            echo "ERROR: EXTRA_ENV entries must be NAME=value assignments" >&2
            exit 2
        fi
        name="${assignment%%=*}"
        if [[ "$SGLANG_SECURE_LAUNCH" == "1" ]]; then
            case "$name" in
                SGLANG_SECURE_LAUNCH|SGLANG_TRUST_REMOTE_CODE|SGLANG_ENABLE_METRICS|\
                SGLANG_ALLOW_LOCAL_MEDIA|SGLANG_ALLOW_REMOTE_MEDIA|\
                SGLANG_MAX_QUEUED_REQUESTS|SGLANG_API_KEY|SGLANG_ADMIN_API_KEY|\
                SGLANG_API_KEY_FILE|SGLANG_ADMIN_API_KEY_FILE|\
                SGLANG_ENABLE_GRPC|SGLANG_GRPC_PORT|\
                SGLANG_USE_PICKLE_IPC|SGLANG_TEST_SCRIPTED_RUNTIME*|\
                SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE|MASTER_ADDR|MASTER_PORT|\
                NCCL_SOCKET_IFNAME|GLOO_SOCKET_IFNAME|NCCL_IB_DISABLE|NCCL_COMM_ID|\
                DUMPER_*)
                    echo "ERROR: EXTRA_ENV cannot override protected setting $name" >&2
                    exit 2
                    ;;
            esac
        fi
        export "$assignment"
    done
}

apply_extra_env

load_secret_file() {
    local value_name=$1 file_name=$2
    local value="${!value_name:-}" secret_file="${!file_name:-}"
    if [[ -z "$value" && -n "$secret_file" ]]; then
        if [[ ! -f "$secret_file" || ! -r "$secret_file" ]]; then
            echo "ERROR: $file_name is not a readable regular file" >&2
            exit 2
        fi
        value="$(<"$secret_file")"
        if [[ -z "$value" || "$value" == *$'\n'* || "$value" == *$'\r'* ]]; then
            echo "ERROR: $file_name must contain exactly one secret line" >&2
            exit 2
        fi
        printf -v "$value_name" '%s' "$value"
    fi
}

case "$SGLANG_TRUST_REMOTE_CODE" in
    0|1) ;;
    *) echo "ERROR: SGLANG_TRUST_REMOTE_CODE must be 0 or 1" >&2; exit 2 ;;
esac
case "$SGLANG_ENABLE_METRICS" in
    0|1) ;;
    *) echo "ERROR: SGLANG_ENABLE_METRICS must be 0 or 1" >&2; exit 2 ;;
esac

if [[ "$SGLANG_SECURE_LAUNCH" == "1" ]]; then
    if [[ -n "${SGLANG_API_KEY:-}" || -n "${SGLANG_ADMIN_API_KEY:-}" ]]; then
        echo "ERROR: secure image launches require file-backed credentials" >&2
        echo "Use SGLANG_API_KEY_FILE and SGLANG_ADMIN_API_KEY_FILE." >&2
        exit 2
    fi
    for secret_file_var in SGLANG_API_KEY_FILE SGLANG_ADMIN_API_KEY_FILE; do
        secret_file="${!secret_file_var:-}"
        if [[ -z "$secret_file" || ! -f "$secret_file" || ! -r "$secret_file" || -L "$secret_file" ]]; then
            echo "ERROR: $secret_file_var must reference a readable, non-symlink regular file" >&2
            exit 2
        fi
    done
else
    load_secret_file SGLANG_API_KEY SGLANG_API_KEY_FILE
    load_secret_file SGLANG_ADMIN_API_KEY SGLANG_ADMIN_API_KEY_FILE
fi

if [[ "$SGLANG_SECURE_LAUNCH" == "0" && ( -n "${SGLANG_API_KEY:-}" || -n "${SGLANG_ADMIN_API_KEY:-}" ) ]]; then
    if [[ -z "${SGLANG_API_KEY:-}" || -z "${SGLANG_ADMIN_API_KEY:-}" ]]; then
        echo "ERROR: configure both SGLANG_API_KEY and SGLANG_ADMIN_API_KEY" >&2
        exit 2
    fi
    if (( ${#SGLANG_API_KEY} < 32 || ${#SGLANG_ADMIN_API_KEY} < 32 )); then
        echo "ERROR: API and admin keys must each contain at least 32 characters" >&2
        exit 2
    fi
    if [[ "$SGLANG_API_KEY" == "$SGLANG_ADMIN_API_KEY" ]]; then
        echo "ERROR: API and admin keys must be distinct" >&2
        exit 2
    fi
fi
if [[ -n "$MAX_QUEUED_REQUESTS" && ! "$MAX_QUEUED_REQUESTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: SGLANG_MAX_QUEUED_REQUESTS must be a positive integer" >&2
    exit 2
fi

EXTRA_ARGS_ARRAY=()
if [[ -n "$EXTRA_ARGS" ]]; then
    read -r -a EXTRA_ARGS_ARRAY <<< "$EXTRA_ARGS"
fi
if [[ "$SGLANG_SECURE_LAUNCH" == "1" ]]; then
    for arg in "${EXTRA_ARGS_ARRAY[@]}"; do
        case "$arg" in
            --api-key|--api-key=*|--admin-api-key|--admin-api-key=*|\
            --trust-remote-code|--trust-remote-code=*|--enable-metrics|--enable-metrics=*|\
            --max-queued-requests|--max-queued-requests=*|\
            --tokenizer-worker-num|--tokenizer-worker-num=*|--grpc-mode|--grpc-mode=*|\
            --encoder-only|--encoder-only=*|--language-only|--language-only=*|\
            --encoder-urls|--encoder-urls=*|\
            --encoder-bootstrap-port|--encoder-bootstrap-port=*|\
            --encoder-register-urls|--encoder-register-urls=*|\
            --use-ray|--use-ray=*|\
            --enable-igw|--enable-igw=*|\
            --enable-custom-logit-processor|--enable-custom-logit-processor=*|\
            --kv-events-config|--kv-events-config=*|\
            --enable-forward-pass-metrics|--enable-forward-pass-metrics=*|\
            --forward-pass-metrics-ipc-name|--forward-pass-metrics-ipc-name=*|\
            --forward-pass-metrics-worker-id|--forward-pass-metrics-worker-id=*|\
            --enable-lora|--enable-lora=*|--lora-paths|--lora-paths=*|\
            --disaggregation-mode|--disaggregation-mode=*|\
            --remote-instance-weight-loader-start-seed-via-transfer-engine|\
            --remote-instance-weight-loader-start-seed-via-transfer-engine=*|\
            --remote-instance-weight-loader-seed-instance-ip|\
            --remote-instance-weight-loader-seed-instance-ip=*|\
            --remote-instance-weight-loader-seed-instance-service-port|\
            --remote-instance-weight-loader-seed-instance-service-port=*|\
            --remote-instance-weight-loader-send-weights-group-ports|\
            --remote-instance-weight-loader-send-weights-group-ports=*|\
            --remote-instance-weight-loader-backend|--remote-instance-weight-loader-backend=*|\
            --engine-info-bootstrap-port|--engine-info-bootstrap-port=*|\
            --modelexpress-config|--modelexpress-config=*|\
            --tool-server|--tool-server=*|\
            --enable-elastic-expert-backup|--enable-elastic-expert-backup=*|\
            --elastic-ep-backend|--elastic-ep-backend=*|\
            --moe-a2a-backend|--moe-a2a-backend=*|\
            --speculative-moe-a2a-backend|--speculative-moe-a2a-backend=*|\
            --pipeline-parallel-size|--pipeline-parallel-size=*|--pp-size|--pp-size=*|\
            --data-parallel-size|--data-parallel-size=*|--dp-size|--dp-size=*|\
            --nnodes|--nnodes=*|--node-rank|--node-rank=*|\
            --dist-init-addr|--dist-init-addr=*|--nccl-init-addr|--nccl-init-addr=*|\
            --nccl-port|--nccl-port=*|\
            --config|--config=*)
                echo "ERROR: EXTRA_ARGS cannot override protected option $arg" >&2
                exit 2
                ;;
        esac
    done
fi

# --- Setup environment ---
activate_conda
setup_rdna4_env

echo "=============================================="
echo "$PRESET — SGLang on 2x R9700 RDNA4"
echo "PyTorch $(python -c 'import torch; print(torch.__version__)')"
echo "Triton  $(python -c 'import triton; print(triton.__version__)')"
echo "Model:  $MODEL"
echo "Quant:  ${QUANT:-none}  Context: $CTX  Port: $PORT"
echo "=============================================="

# --- Build command ---
if [[ "$SGLANG_SECURE_LAUNCH" == "1" ]]; then
    CMD=(/usr/local/libexec/rdna4/secure-launch.py)
else
    CMD=(python -m sglang.launch_server)
fi
CMD+=(
    --model-path "$MODEL"
    --tensor-parallel-size "$TP"
    --dtype "$DTYPE"
    --kv-cache-dtype "$KV_DTYPE"
    --context-length "$CTX"
    --mem-fraction-static "$MEM"
    --max-running-requests "$MAX_RUNNING"
    --chunked-prefill-size "$CHUNKED"
    # NOTE: --num-continuous-decode-steps remains INERT in v0.5.15 (rechecked
    # 2026-07-12: zero runtime readers under /data/sgl-v0515/python/sglang/srt;
    # only the dataclass default + argparse def). The per-preset DECODE_STEPS
    # values have NO runtime
    # effect; kept harmless for forward-compat. Do NOT tune DECODE_STEPS for perf.
    --num-continuous-decode-steps "$DECODE_STEPS"
    --attention-backend "$ATTN_BACKEND"
    # RDNA4 + v0.5.14 cuda-graph fix (2026-06-26): v0.5.14's new FULL decode-graph
    # backend captures the TP all-reduce INTO the graph; without an RCCL communicator
    # warmed up FIRST, channel-init runs *during* hipGraph capture and DEADLOCKS at TP=2
    # (server boots, prints "ready", then wedges before serving — TP0 busy / TP1 futex).
    # pre_warm_nccl does one warmup all_reduce before capture so the channels already
    # exist at replay. Its docstring claims "default: enabled for AMD/HIP" but the code
    # never sets it (stays False) — upstream bug; PR-candidate to default it True on HIP.
    # HIP-only-applicable + a ~0.2s no-op at TP=1 / cuda-graph-off, so pass unconditionally.
    --pre-warm-nccl
    --watchdog-timeout "$WATCHDOG"
    --port "$PORT"
    --host 0.0.0.0
)
if [[ "$SGLANG_SECURE_LAUNCH" == "0" ]]; then
    [[ -n "$MAX_QUEUED_REQUESTS" ]] && CMD+=(--max-queued-requests "$MAX_QUEUED_REQUESTS")
    [[ "$SGLANG_TRUST_REMOTE_CODE" == "1" ]] && CMD+=(--trust-remote-code)
    [[ "$SGLANG_ENABLE_METRICS" == "1" ]] && CMD+=(--enable-metrics)
    if [[ -n "${SGLANG_API_KEY:-}" ]]; then
        CMD+=(--api-key "$SGLANG_API_KEY" --admin-api-key "$SGLANG_ADMIN_API_KEY")
    fi
fi

# FORCE_FP8=1 → runtime FP8 quantization of a BF16/FP16 base (serve a BF16 dir as FP8), applied
# after all preset + config-detect logic so it wins regardless of the preset's hard-set QUANT.
# Used by the FP8 bake-off matrix to serve BF16 bases (no prebuilt FP8 checkpoint) as runtime-FP8.
[[ "${FORCE_FP8:-}" == "1" ]] && QUANT="fp8"
# QUANT_OVERRIDE=<method> serves a checkpoint whose quant method differs from the preset's (e.g. the Quark MXFP4
# Qwen3.8 build through the qwen38 preset); empty keeps the preset's choice.
[[ -n "${QUANT_OVERRIDE:-}" ]] && QUANT="$QUANT_OVERRIDE"
[[ -n "$QUANT" ]] && CMD+=(--quantization "$QUANT")
[[ -n "$FP8_GEMM_BACKEND" ]] && CMD+=(--fp8-gemm-backend "$FP8_GEMM_BACKEND")
[[ -n "$TOKENIZER" ]] && CMD+=($TOKENIZER)
[[ -n "$MAMBA_CACHE" ]] && CMD+=($MAMBA_CACHE)
[[ -n "$CHAT_TEMPLATE" ]] && CMD+=($CHAT_TEMPLATE)
[[ -n "$REASONING" ]] && CMD+=($REASONING)
[[ -n "$TOOL_CALL_PARSER" ]] && CMD+=(--tool-call-parser "$TOOL_CALL_PARSER")
[[ -n "$CUSTOM_AR" ]] && CMD+=($CUSTOM_AR)
# R9700 #36: ENABLE_WARMUP=1 overrides any preset's --skip-server-warmup so warmup runs and the
# CUDA graphs CAPTURE (skip-warmup returns health=200 before capture -> everything runs eager).
# Needed for spec decode, where the small draft is launch-bound and only fast under cuda-graph.
[ -n "${ENABLE_WARMUP:-}" ] && WARMUP=""
[[ -n "$WARMUP" ]] && CMD+=($WARMUP)
# Most presets conservatively disable overlap scheduling. Keep that default,
# but allow production A/B tests without editing a model preset.
[[ "${ENABLE_OVERLAP_SCHEDULE:-}" == "1" ]] && OVERLAP=""
[[ -n "$OVERLAP" ]] && CMD+=($OVERLAP)
(( ${#EXTRA_ARGS_ARRAY[@]} > 0 )) && CMD+=("${EXTRA_ARGS_ARRAY[@]}")

# CUDA graph: either --disable-cuda-graph or --cuda-graph-bs-decode <sizes> (v0.5.20 retired the
# --cuda-graph-bs / --cuda-graph-max-bs aliases, #38375; --cuda-graph-max-bs is now ambiguous at argparse).
# DISABLE_CUDA_GRAPH=1 forces graphs OFF regardless of preset — use for AGENTIC evals.
# Hypothesis under test (2026-06-26): v0.5.14's FULL decode-graph (padded fixed-bs capture)
# diverges slightly from eager and, at temp=0 over a long multi-turn rollout, compounds into
# different trajectories/resolves (coder-30b SWE-bench smoke: graph-on 5/15 vs a v0.5.13
# reference of 9/15 — eager A/B on v0.5.14 pending to confirm). Prior bake-offs ran
# --disable-cuda-graph, so keep evals eager; cuda-graph-on stays the throughput default.
[[ "${DISABLE_CUDA_GRAPH:-}" == "1" ]] && CUDA_GRAPH="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
# FORCE_CUDA_GRAPH=1 turns graphs ON even for a preset that hard-disables them — the graph-on
# arm of a decode A/B (README next step 2, qwen38 2026-09-19). Never set it for a bake-off lane.
[[ "${FORCE_CUDA_GRAPH:-}" == "1" ]] && CUDA_GRAPH=""
CMD+=($CUDA_GRAPH)

if [[ "${LAUNCH_DRY_RUN:-}" == "1" ]]; then
    redact_next=0
    printf '[launch dry-run]'
    for arg in "${CMD[@]}"; do
        if (( redact_next )); then
            printf ' %q' '<redacted>'
            redact_next=0
            continue
        fi
        printf ' %q' "$arg"
        case "$arg" in
            --api-key|--admin-api-key) redact_next=1 ;;
        esac
    done
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
