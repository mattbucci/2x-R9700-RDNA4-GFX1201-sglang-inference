# SGLang v1.0.1 RDNA4 patches

This directory contains the **14 active numeric patches** applied to pristine SGLang v1.0.1 for the
2× Radeon AI PRO R9700 serving stack. The v1.0.1 tree is `/data/sgl-v101` with the conda environment
`sglang-triton36-v101`; v1.0.0 (`/data/sgl-v100`, `sglang-triton36-v100`) is the rollback.

Each patch covers one subsystem or one model family. The series is the squash of the 138-patch v1.0.0
series: [Former patch numbers](#former-patch-numbers) maps the old numbers onto the 14 patches and
[Not carried on v1.0.1](#not-carried-on-v101) lists the ones left out.

Validation receipts:

- [v1.0.1 rebase and squash](v101-rebase-2026-12-21.md)
- [v1.0.0 rebase](v100-rebase-2026-12-04.md)
- [v0.5.23 rebase](v0523-rebase-2026-11-15.md)
- [v0.5.22 rebase](v0522-rebase-2026-10-19.md)
- [v0.5.20 rebase](v0520-rebase-2026-09-19.md)
- [v0.5.18 rebase](v0518-rebase-2026-08-29.md)
- [v0.5.16 rebase](v0516-rebase-2026-07-27.md)
- [v0.5.15 base](v0515-rebase-2026-07-11.md)
- [North Mini Code and Laguna extension](v0515-north-laguna-2026-07-12.md)
- [North/Laguna performance](../benchmarks/north-laguna-v0515-r9700-2026-07-12.md)

## Apply and replay

The supported setup path applies the numeric series in filename order:

```bash
scripts/setup.sh
```

For an isolated replay, start with a pristine v1.0.1 worktree and fail immediately on any bad patch:

```bash
target=/tmp/sglang-v101-replay
git clone --branch v1.0.1 --depth 1 https://github.com/sgl-project/sglang.git "$target"
for patch in "$PWD"/patches/[0-9]*.patch; do
    git -C "$target" apply --check "$patch"
    git -C "$target" apply "$patch"
done
```

Every series change must pass:

1. **Pristine replay:** every numeric patch applies, with no skips or fallback mode.
2. **Tree equivalence:** the replayed delta matches the intended `/data/sgl-v101` delta byte-for-byte.
3. **No double apply:** each patch is rejected on the fully patched tree.

Also run `git diff --check`, focused unit/GPU tests, and the affected model capability checks.

Two CPU-only checks catch what the apply and byte gates cannot: a hunk that applies cleanly but names a
symbol upstream removed.

```bash
# undefined names in every file the series touches (from an env that has pyflakes; assert it loaded)
grep -h '^+++ b/.*\.py$' patches/[0-9]*.patch | sed 's#^+++ b/##' | sort -u \
  | (cd /data/sgl-v101 && xargs ~/miniforge3/envs/sglang-triton36-v0518/bin/python -m pyflakes) | grep 'undefined name'
# expected residue on v1.0.1: none (two star-import notices in kernels/aot/python/sgl_kernel/__init__.py)
# every model module imports (GPU hidden; "driver-init-only" modules need a real card and are not a verdict)
HIP_VISIBLE_DEVICES= python scripts/eval/registry_import_preflight.py
```

The import check runs in `sglang-triton36-v101`. Then an offline `prepare_server_args` + `publish()` smoke
for a hybrid preset (the secure-launch resolver test) before the first GPU boot.

## Current tree roles

| Path | Role |
|---|---|
| `/data/sgl-v101` | Serving and development tree for v1.0.1 plus this series |
| `/data/sgl-v100` | Retained v1.0.0 tree (`sglang-triton36-v100`): the rollback, and the tree the `inkling2` preset serves from. Its series is the repository before the v1.0.1 promotion |
| `/data/sgl-v0523` | Retained v0.5.23 rollback tree (`sglang-triton36-v0523`); its series is the repository before the v1.0.0 promotion |
| `/data/sgl-v0522` | Retained v0.5.22 rollback tree (`sglang-triton36-v0522`), untouched |
| `/data/sgl-v0520` | Retained v0.5.20 rollback tree (`sglang-triton36-v0520`), untouched |
| `/data/sgl-v0518` | Retained v0.5.18 rollback tree (`sglang-triton36-v0518`), untouched |
| `patches/` | Reviewable source of truth for the serving-tree delta |
| temporary pristine worktree | Replay and equivalence validation only |

## Active patch index

One row per patch: what it makes work on gfx1201, with its main switches and kernels. Several kernels are
off in code and exported by the launch preset they were gated on; `scripts/launch.sh` holds the preset
defaults. Per-change measurements and receipts are in the v1.0.0 index (the repository before the v1.0.1
promotion) and under `benchmarks/`.

| # | Patch | Purpose |
|---:|---|---|
| 001 | `rdna4-core-enablement` | Base HIP compatibility for the supported model set: model, configuration, attention and cache fixes, including the FP32 attention tensor-parallel sum on HIP (`layer_boundary/ops.attn_tp_all_reduce`). Disables the `torch.compile` paths that stall on HIP for rotary, sampling and embedding operations, guards the CUDA-only `sgl_kernel` and `infllm_v2` imports with native fallbacks or sentinels, and adds gfx12xx to the native `sgl_kernel` ROCm architecture list (`kernels/aot/setup_rocm.py`). Makes `q`, `k` and `v` contiguous after the qkv split in the Llama and Ministral3 attention forward. Reclaims temporary FP8 load allocations before KV-pool sizing and extends the unbalanced-loading timeout for large TP checkpoints on a cold page cache. Retries the startup `/freeze_gc` post for up to 30 s, so a boot with `--skip-server-warmup` does not run unfrozen. |
| 002 | `rdna4-moe-serving` | MoE on HIP: a PyTorch fused top-k in place of `sgl_kernel.topk_softmax`, no `torch.compile` on six MoE helpers, masked loads, gfx1201 launch defaults and a `BLOCK_SIZE_K` clamped to the quant block in the Triton fused-MoE kernel, and guarded FlashInfer, AITER and `sgl_kernel` imports. Routing: grouped sigmoid top-k in torch when the fused router is off, the unified Triton sigmoid router on HIP with Laguna's gate GEMV in checkpoint BF16, and a zero bias in place of a None `correction_bias` for bias-free sigmoid routers (Cohere2, North). Quantized experts: the W4A16 MoE backend on ROCm with GELU experts (Gemma 4), merged GLM gate/up projections kept in BF16 when the checkpoint excludes them from quantization, Quark MXFP4 checkpoints without AITER through a Triton GEMM/GEMV (`kernels/ops/gemm/mxfp4_w4a8_rdna4.py`), and block-FP8 routed experts for up to four decode rows as W8A16 in two launches (`SGLANG_RDNA4_FP8_MOE_DECODE=1`). Ships measured gfx1201 FP8 MoE configs (eight E=128 block-FP8 files, North, Laguna, Flint) and fused-MoE tuner support for North, Laguna and Flint. Also carries a torch per-expert FP8 fallback (`RDNA4_TORCH_FP8_MOE=1`) and a standalone hybrid W4A16 MoE module with its HIP skinny GEMM (`SGLANG_MOE_HYBRID_W4A16`) that no serving path calls. |
| 003 | `rdna4-awq-int4` | Native HIP AWQ GEMV kernels for gfx1201 (`awq_gemv_hip.cu`, built by `scripts/build_awq_gemv.sh`). Dense batch-one AWQ decode dispatches through the native GEMV path. BF16 is listed among the AWQ activation dtypes on HIP, so `--quantization awq --dtype bfloat16` passes the loader's supported-dtype check. |
| 004 | `rdna4-fp8-linear-and-kv` | Dense block-FP8 linears run the Triton W8A8 GEMM with correctness-gated gfx1201 configs at the six per-rank shapes of Qwen3.8-27B-FP8 under TP=2; `SGLANG_RDNA4_TORCH_FP8_LINEAR=1` forces the torch dequant fallback. Two native HIP kernels read the BF16 activation directly: a W8A16 GEMV for one row (`fp8_gemv_hip.cu`, `SGLANG_RDNA4_FP8_GEMV=1`) and a W8A16 WMMA GEMM for 2 to 32 rows (`fp8_gemm_bf16_hip.cu`, `SGLANG_RDNA4_FP8_GEMM_BF16=1`). The per-channel FP8 linear fallback runs as one fused quantizer and one epilogue around `torch._scaled_mm` (`SGLANG_HIP_FP8_FALLBACK_FUSED=0` restores the unfused path). Loading: ModelOpt FP8 checkpoints on ROCm, corrected padding in dynamic per-token activation quantization, compressed-tensors FP8 MLPs TP-sharded with the DeltaNet state projections replicated, and guards for unsupported Quark paths. FP8 KV cache: descales derived from the actual cache dtype with saturation before the ROCm FP8 store, static-scale K/V conversion and cache scatter fused into one Triton launch, and Laguna's `quant_config` and `k_scale` / `v_scale` names bound so `--kv-cache-dtype auto` resolves the checkpoint's FP8 KV scheme. |
| 005 | `rdna4-attention-kernels-and-splitkv-routes` | Extend kernel: the prefix QK as a BF16 upcast of the cached K or as the fp8 WMMA form (`SGLANG_EXTEND_FP8_QK=1`), hardware fp8 casts on gfx120x (`SGLANG_EXTEND_HWCVT`), an optional dense BF16 scratch for the prefix K (`SGLANG_EXTEND_BF16_GATHER`) and tile overrides (`SGLANG_EXTEND_TILE`, `SGLANG_EXTEND_TILE_BY_DIM`, 16-row query tiles at head dim 512). Decode: the `num_kv_splits` default raised from 16 to 64 (`SGLANG_KV_SPLITS_OVERRIDE` forces a value), one stage-1 block per KV split on gfx12 where upstream's split loop would halve that grid (`SGLANG_RDNA4_DECODE_SPLIT_LOOP=1` restores the loop; the grid is logged), BF16 P·V with FP32 accumulation in the grouped GQA kernel, FP32 softcapping, and value-head dimensions read from hybrid KV pools without assuming layer zero is attention. Split-KV speculative verify: the kernel enabled on gfx1201 with a 16-row tile floor, a streamed combine stage at 8 warps (`SGLANG_SPLITKV_COMBINE_WARPS`), a GQA-grouped prefix stage (`SGLANG_RDNA4_VERIFY_GQA=1`), a causal sliding-window prefix stage (`SGLANG_RDNA4_SPLITKV_WINDOW=1`), hardware fp8 casts (`SGLANG_SPLITKV_HWCVT`), and an opt-in split-KV tree-verify kernel that stays off by default. A cache-hit extend of up to `SGLANG_EXTEND_SPLITKV_MAX_TOKENS` tokens on a prefix of at least `SGLANG_EXTEND_SPLITKV_MIN_PREFIX` routes through the split-KV kernel in `SGLANG_EXTEND_SPLITKV_TILE`-row chunks, including layers with learned attention sinks. A one-pass HIP prefill attention kernel serves single-sequence extends on the fp8 KV pool at head dim 256 with 6:1 GQA (`SGLANG_HIP_PREFILL_ATTN`, source in `kernels/aot/csrc/attention/prefill_attn_fp8_hip/`, built by `scripts/build_prefill_attn_hip.sh`). Upstream's table QK-norm and RoPE kernel (`table_qk_norm_rope.py`) writes its Q and K rows through two masked stores on HIP: Triton 3.6's AMD buffer-ops pass rejects a store through a pointer selected from two buffers on gfx1201. |
| 006 | `rdna4-recurrent-hybrids` | Kernel fixes for Mamba2 and DeltaNet hybrids: divergent SSD state-pointer selection becomes value selection that AMD buffer-op lowering accepts, and recurrent convolution state loads are cast to the input dtype. Qwen3-Next keeps its TP-sharded recurrent state apart from Qwen3.5's replicated DeltaNet state, and RadixAttention stays out of the W4A16 quant-method construction path. Qwen3.5/3.8 layouts: `SGLANG_RDNA4_DELTANET_TP_SPLIT=1` returns the DeltaNet projections to the head-sharded layout (with a tuned block-FP8 GEMM config for `N=8192,K=5120`), and Quark MXFP4 checkpoints serve the dense MLP TP-split (`SGLANG_RDNA4_REPLICATE_MLP=1` restores the replicated layout). The DeltaNet `in_proj_ba` runs as a one-launch Triton BF16 GEMV up to 16 rows (`SGLANG_RDNA4_SKINNY_BA_GEMV=1`) and as one fixed, row-count-independent Triton tile above that (`SGLANG_RDNA4_BA_ROW_INVARIANT`), which a prefix-cache hit needs to repeat the cold prefill bit for bit. A bare `--mamba-radix-cache-strategy auto` resolves `no_buffer` on HIP, `NemotronH_Nano_Omni_Reasoning_V3` is registered as a Mamba radix-cache architecture, and an EAGLE3 draft with a decoupled `head_dim` loads under transformers 5.x. |
| 007 | `laguna-cohere-north` | Cohere2 MoE (North) is classified as hybrid SWA so it receives valid layer and window cache metadata, and Hugging Face's inclusive SWA window is converted to SGLang's exclusive distance for both layers and backend metadata. North selects the checkpoint-declared RMSNorm; older configurations keep the centered Cohere LayerNorm. The HIP Triton RMSNorm path covers standard weights and fuses Laguna's query/key head norms. Laguna's custom training-time BPE regex is preserved, so Transformers does not apply its Mistral rewrite to local checkpoints. The Cohere Command tool-call detector recovers a missing tool name when `tool_call_id` or a string `function` field exactly matches an exposed function name. |
| 008 | `gemma4` | Dense Gemma 4 MLPs are built in BF16 or quantized form from the checkpoint ignore rules, and the vision and audio towers load through their preserved BF16 Linear modules. The vision pooler runs its pooling matmul in FP32 and zeroes padding patch positions before pooling, matching the HF reference; image and video frames pass through the vision tower one at a time. `gemma4_unified` resolves to transformers' native `Gemma4UnifiedConfig`, so the encoder-free 12B gets `vision_config.model_patch_size`. `GemmaRMSNorm.forward_hip` takes upstream's one-launch Triton Gemma kernels on HIP without AITER (`SGLANG_RDNA4_TRITON_GEMMA_RMSNORM=1`; code default off, exported by the FP8 `qwen38` preset). |
| 009 | `rdna4-tp-communication` | HIP custom all-reduce setup runs without the `amdsmi` Python binding and logs the path a group reduces on (`[AR] All-reduce call path: ...`). On a group that is not fully XGMI-linked, the one-stage custom all-reduce allocates its staging buffer as uncached fine-grained memory (`allocate_meta_buffer`) and `should_custom_ar` declines every input that does not fit it (`SGLANG_RDNA4_CUSTOM_AR_MAX_BYTES` lowers the limit), so prefill chunks stay on RCCL. Laguna, Qwen3-MoE and GLM-4.5 MoE opt out of the HIP FP32 attention all-reduce through the `PLAIN_ADD_BF16_SUM` residual-update policy. `SGLANG_HIP_BF16_ATTN_SUM=1` sends the attention sum of a two-rank group on a BF16 wire, which returns the same bits as the FP32 detour. |
| 010 | `flint` | Flint's turn grammar; the model itself ships upstream. `FlintDetector` serves `--tool-call-parser flint` (upstream maps the name to the plain GLM-4.7 detector), and `--grammar-backend flint` is XGrammar with an optional `<think>` block before every constraint (structural tags in `constrained/flint_structural_tags.py`). `DECLARED_ORDER_TOOLS = ("edit",)` keeps the declared key order of the `edit` tool, which Flint writes intent-first; every other tool keeps its metadata keys after the payload keys. |
| 011 | `parsers-and-api` | `MistralCommonBackend` tokenizers reroute to `TokenizersBackend` so rendered special tokens keep their IDs, and the Devstral tool-call parser recovers streamed calls that omit the outer marker and holds tool-name prefixes until the argument marker resolves the call. The finish reason is `tool_calls` only when structured calls survive parsing; otherwise the original content and finish metadata are restored. Under `tool_choice: "none"` the tools stay in the prompt, so an agent's compaction request reuses its cached prefix: the Inkling parsers sample under a structural tag that excludes the invoke kinds, and parsers whose call opener is one added token get a logit ban on it (`SGLANG_TOOL_CHOICE_NONE_KEEPS_TOOLS=0` restores the drop). A top-level `enable_thinking: false` turns thinking off, and a prefill whose sampled row holds NaN is aborted with a 500 and never inserted into the prefix cache (`SGLANG_RDNA4_PREFILL_NAN_GUARD=0` restores upstream behaviour). Single-node distributed init binds to loopback, and dictionary Qwen vision configuration is wrapped for attribute-based access. |
| 012 | `qwen4` | Qwen4-35B-A3B without `--trust-remote-code`: the processor is the stock `Qwen3VLProcessor` built from the checkpoint's image and video processor configs. Triton kernels score the QSA indexer when TileLang is absent (`SGLANG_QSA_TRITON_MQA=0` restores torch), and the packed sparse decode gives each 64-token slice of the selected tokens its own program, merged by a log-sum-exp kernel (`SGLANG_QSA_SPLITK_DECODE=1`). Decode rows leave hipBLASLt: BF16 linears of up to four rows go through a Triton GEMV (`SGLANG_RDNA4_BF16_GEMV=1`) and the hyper-connection low-rank mix runs in two plain launches (`SGLANG_RDNA4_HC_MIX=1`); the routed-expert decode kernel is in patch 002. The pinned n-gram table is ordinary host memory registered at its exact size (`SGLANG_QWEN4_PLE_HOST_REGISTER=1`) and can sit on reserved huge pages (`SGLANG_QWEN4_PLE_HOST_PAGES`: `default`, `thp` or `hugetlb`; `scripts/qwen4_hugepages.sh reserve`). |
| 013 | `rdna4-misc-kernels-and-paging` | Upstream paged experts (`--enable-paged-experts`) build on ROCm: the JIT kernel includes `hip_runtime.h`, uses `sglang::bf16_t` and a 64-bit wave32 shuffle and ballot mask, and reads `wall_clock64()` for the disk tier's timeout; the pinned host store falls back to libc's `memfd_create` through ctypes. An opt-in deferred LM head for the one-row decode step serves greedy requests through an int8 arg-max filter and runs the unchanged BF16 head on every unproven step (`SGLANG_RDNA4_INT8_LM_HEAD=1`, kernel `lm_head_int8_hip.cu`, built by `scripts/build_lm_head_int8.sh`). HIP batch-invariant MM/BMM uses two Triton pipeline stages to fit gfx1201's 64 KiB LDS limit, and the NGRAM tree-reconstruct kernel has a GPU-vectorized fallback. EVS video embeddings route through the combined path, and MHA DCP groups that cross TP K/V-head replica blocks are rejected before distributed initialization. The looped Qwen3.8-27B core adapter runs layers 24..39 several times (`SGLANG_RDNA4_QWEN38_LOOP_PASSES`, `SGLANG_RDNA4_QWEN38_LOOP_CKPT`); with the switch off no path changes. |
| 014 | `mistral5-nano` | Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) at TP=2 on gfx1201: the upstream SGLang `mistral_large_5` model with its AMD gfx950 enablement (open upstream pull requests, Apache-2.0) plus the gfx1201 delta. Text path: a packed MXFP4 W4A16 Triton expert kernel (`kernels/ops/moe/mistral5_mxfp4_emul.py`), a Triton index scorer and a two-pass radix top-k select with a fixed score width so decode captures into a graph, the hardware E4M3 cast in the FP8 rows of the sparse attention kernel, and the gfx950-only gates relaxed. MTP uses the upstream fused Triton GDP kernels with verify routed to them on ROCm (`SGLANG_GDP_ROCM_KERNELS`: FLA default, fused Triton for an A/B). Image input uses the bare-tekken Pixtral processor with the vision tower split across the two TP ranks (`SGLANG_MISTRAL5_VISION_STREAM` keeps the tower in host memory; `SGLANG_MISTRAL5_TEXT_ONLY=1` leaves it unloaded, and the server then is a text model that answers image input with HTTP 400). The wide-residual block operations run as one launch each, enabled per kernel by a bit-equality check at model construction (`SGLANG_SHORTCUT_FUSED_BLOCK_OPS`); the read runs on the matrix instruction of the BF16 matmul it replaces (`SGLANG_SHORTCUT_FUSED_READ`). The MoE router sorts with a stable sort on ROCm (`SGLANG_SHORTCUT_STABLE_ROUTER_TIES`), which makes greedy output repeatable; files, switches and measurements are in [experiments/21-mistral5-nano](../experiments/21-mistral5-nano/README.md). Images are encoded and cached one at a time, so device memory does not grow with their number. |

### Former patch numbers

Numbers of the v1.0.0 series that each patch contains.

| Patch | Former numbers |
|---:|---|
| 001 | 001 002 003 007 008 028 042 048 169 |
| 002 | 004 031 032 033 037 060 066 075 076 078 079 097 116 117 118 163 |
| 003 | 006 030 041 |
| 004 | 005 039 044 045 074 077 082 106 122 128 176 |
| 005 | 011 027 047 065 086 087 100 107 108 109 110 111 112 125 126 131 172 173 175 |
| 006 | 016 036 046 049 055 073 114 120 121 124 141 |
| 007 | 062 081 089 090 091 093 095 |
| 008 | 023 024 025 026 098 123 |
| 009 | 080 084 085 119 129 130 |
| 010 | 105 132 |
| 011 | 015 040 056 083 092 096 140 142 151 168 |
| 012 | 158 160 161 162 165 166 167 |
| 013 | 057 058 088 094 127 154 155 156 |
| 014 | none; the Mistral 5 Nano port starts on v1.0.1 |

## Not carried on v1.0.1

Upstream v1.0.1 ships Inkling 2 itself (model, HIP kernels, MTP draft, rel-bias split-KV verify,
`gate_sink`), and it collides with the local port on 13 files, so the series leaves the port out. Upstream's
model serves on gfx1201 at about half the port's decode speed
([receipt](v101-rebase-2026-12-21.md)), so `scripts/launch.sh inkling2` serves the port from the v1.0.0 tree,
whose series (the repository before the v1.0.1 promotion) keeps every patch listed here.

- **133 134 135 136 137 138 139:** the local Inkling 2 port (per-token attention sinks, Triton kernels, the
  model, HIP expert and projection kernels, decode launch fusion, expert GEMM tile policy). Upstream's model
  replaces it and uses `gate_sink` in its rel-bias verify.
- **143 145 147 174:** Inkling 2 DSpark, the grouped rel-bias split-KV kernel, width-1 verify rows and the
  int32 slot rail, all specific to the local port.
- **144:** verify-as-decode was the Inkling DSpark verify route. Upstream serves that verify with its
  rel-bias split-KV kernel.
- **146 148:** the DSpark no-draft tier by batch size and the verify-width cost policy that depends on it.
  Upstream rewrote the worker (`dspark_worker_v2`).
- **149 150 153:** Inkling 2 LoopCD (logit mode, lazy reference visits, hidden mode and options), specific
  to the local port.
- **152:** the Inkling 2 verified KV prefill projection, specific to the local port.
- **141 (part):** upstream takes the fp32 GDN state snapshot by default, so that half is dropped and
  `SGLANG_RDNA4_GDN_FP32_SNAPSHOT` is a no-op. The row-invariant `in_proj_ba` GEMM stays in patch 006.
- **157:** upstream maps the `qwen4` and `qwen4_moe` release config names (`normalize_qwen4_config_dict`).
- **159:** upstream ships the `qwen4` reasoning parser, effort mapping and special-token handling.
- **164:** looped Qwen4. LoopCD measured negative on Qwen4, the third-party loop adapter falls under the
  adapter policy (issue #81), and upstream rewrote the `qwen4_exp` forward.
- **170:** covered for Qwen4 by upstream's `_normalize_qwen4_request` (a request's effort and thinking-off
  win over server defaults). No preset sets a default effort, so the case of the other parsers is not
  carried; `scripts/test/test_default_effort_thinking_off.py` holds the contract.
- **171:** upstream's `get_input_length_error` ends in the OpenAI maximum-context-length sentence.

## Build stack

| Component | Version |
|---|---|
| SGLang | v1.0.1 plus this 14-patch series |
| transformers | 5.19.0 |
| Triton | 3.6.0 |
| PyTorch | 2.11.0+rocm7.2 |
| ROCm | 7.2.3 |
| RCCL | 2.27.7 from the system ROCm installation |

Build the optional native components with:

```bash
scripts/setup_sgl_kernel.sh --env sglang-triton36-v101
scripts/build_awq_gemv.sh --env sglang-triton36-v101
scripts/build_skinny_gemms_int4.sh --env sglang-triton36-v101
scripts/build_fp8_gemv.sh --env sglang-triton36-v101
scripts/build_lm_head_int8.sh --env sglang-triton36-v101
scripts/build_fp8_gemm_bf16.sh --env sglang-triton36-v101
scripts/build_prefill_attn_hip.sh --env sglang-triton36-v101
```

## Related documentation

- Cross-collection counts and lifecycle: [`../PATCHES.md`](../PATCHES.md)
- Launch presets and supported models: [`../README.md`](../README.md)
- Quantization pipeline: [`../scripts/quantize/README.md`](../scripts/quantize/README.md)
- Calibration and pruning patches: [`../llmcompressor-patches/README.md`](../llmcompressor-patches/README.md), [`../ream-patches/README.md`](../ream-patches/README.md)
- Benchmark data and methodology: [`../benchmarks/README.md`](../benchmarks/README.md)
