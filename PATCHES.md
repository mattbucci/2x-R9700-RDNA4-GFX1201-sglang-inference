# Patch collections

The repository carries **138 active patches across three environments**:

| Collection | Target | Count | Purpose |
|---|---|---:|---|
| [`patches/`](patches/README.md) | SGLang v1.0.0 (`/data/sgl-v100`, `sglang-triton36-v100`) | **138** | RDNA4 serving, model compatibility, correctness, and performance |
| [`llmcompressor-patches/`](llmcompressor-patches/README.md) | llmcompressor calibration environment | **1** | Unfused Qwen3 MoE experts for GPTQ calibration |
| [`ream-patches/`](ream-patches/README.md) | Samsung SAIL REAM clone | **1** | Memory-safe, resumable expert merging |

Tooling files that support REAM/REAP are not counted as patches. Upstream contribution drafts live in
[`patches/upstream-prs/`](patches/upstream-prs/README.md) and are not applied to the serving tree.

## SGLang series

Apply the 138 numeric patches in filename order to pristine SGLang v1.0.0. Patch 072 was removed because
transformers 5.12.1 provides the Gemma 4 unified configuration and processor natively. Patch 083 replaces
that count with the Mistral tokenizer-backend correction required by Devstral and Devstral 2. On the
v0.5.16 rebase, patch 059 was dropped because its FuseEP dispatcher target was removed upstream, and patch
097 (JIT fused-gate None-bias guard) was added. The v0.5.18 rebase went to 70 (26 patches
regenerated for upstream's kernel-tree relocation; the upstreamed max-head sizing was dropped from 077; 098 added
for the native Gemma4Unified config). Patch 099 (2026-09-27) accepts the scheduler's `pp_proxy_tensors=` keyword in the DSpark worker (upstream main carries the same fix; without it every DSPARK boot dies on the first forward). Patch 100 (2026-09-27) enables the Triton split-KV speculative-verify kernel on gfx1201 (upstream gates it to gfx95; same lift as upstream PR #39316) with a 16-row WMMA tile floor — it turns DSpark from 0.24x to 1.5x at a 49K context. Patch 103 (2026-10-18) ports the 3090's 066: the Responses-API history merge split a phase-tagged assistant text from its own tool call, which emptied 71% of the 3090's dcode cell; the dcode lane preflight now refuses a server without it. The v0.5.20 rebase stayed at 70 (23 regenerated for the msgspec-record
`ServerArgs` and upstream's gfx1250 branches; upstreamed hunks dropped from 011/049/074/096). The v0.5.22 rebase (2026-10-19) stayed at 73: 099 was dropped as upstreamed, 104 added (WNA16 fused-shared-expert slot), and 26 patches were regenerated for upstream's `layer_boundary` rewrite (the communicator module is gone), the relocated block-FP8 GEMM, and v0.5.22's new HIP `extra_buffer` claim, which 073 now pins back to `no_buffer` on gfx1201. Patch 105 (2026-10-22) adds Flint (RecursiveSI, 40B/2.5B-active MoE coder with sliding-window attention and learned sinks): the vendor's `flint_sglang` kit, written for 0.5.16's `LayerCommunicator`, ported onto the `layer_boundary` stages as an in-tree model, config, tool-call/reasoning parsers and the `flint` grammar backend. Patches 106–108 (2026-10-31 → 11-01) are gfx1201 performance: correctness-gated block-FP8 GEMM configs for qwen38 (cold prefill 1.5–2.5×, decode +2–4 %), the ≤ 16-token split-KV extend route (Laguna 1-token turn 2.2× at 158K) and the fp8 WMMA prefix QK in extend attention (qwen38 197K cold prefill 332 → 211 s, 1-token turn at 176K 10.1 → 5.7 s). Patch 109 (2026-11-01) ports the 3090's v2 of the shared split-KV verify combine kernel (streamed splits, fp32-exact dots, 4 warps, sinks forwarded): bit-identical numerics, spills 1,989 → 346 at head_dim 256, DSpark decode +10–21 %. Patch 110 (2026-11-01) widens 107's route to 64-row chunks (qwen38 1-token turn at 176K 600 → 168 ms warmed; Laguna 16–128-token turns 2.1×).
The v0.5.23 rebase (2026-11-15) went to 99: 063 was dropped as upstreamed (squared ReLU on HIP), 117 and 127 were regenerated, 128 and 131 had one hunk re-anchored, and 105 binds Flint's TopK to its experts (v0.5.23 resolves the output format from the owning experts). Patches 133–135 (2026-11-22) add Inkling-2-Mini: per-token attention sinks in the Triton extend/decode kernels, the RDNA4 Inkling 2 kernels, and the model port (upstream's model is FA4/CuTe/Marlin-only, so the RDNA4 model follows the transformers reference). Patch 140 (2026-11-28) keeps an Inkling request's tools in the prompt under `tool_choice: "none"` and rules the call out with a grammar, so an agent's context compaction reuses its cached prefix and returns a summary rather than raw tool markup. Patch 141 (2026-11-28) makes a qwen38 prefix-cache hit repeat the cold prefill bit for bit: a row-count-independent tile for the DeltaNet `in_proj_ba` above 16 rows and the GDN chunk kernel's fp32 checkpoint in place of the bf16 per-chunk copy (issue #37). Patch 142 (2026-11-28, from the M4's patch 043) extends patch 140 to the other parsers: under `tool_choice: "none"` the tools stay in the prompt and the format's call opener gets a logit ban when it is one added token, so an agent's compaction reuses its cached prefix on qwen38. Patches 143–144 (2026-11-28) add Inkling 2 DSpark speculative decoding: upstream main's `inkling2_mtp` draft, worker and kernels with the DSpark framework hooks they need, the Triton backend in place of FA4, and the target verify run as decode rows (`INKLING_SPEC=1`, opt-in); patch 145 ports the 3090's grouped rel-bias split-KV kernel for the verify's global layers and the draft's bidirectional block pass, which takes it past no-spec at 237K. The v1.0.0 rebase (2026-12-05) went to 118: 043, 061, 103, 104 and 115 were dropped (upstream covers them, or the merge they repaired is gone), 096 was reduced to the single-node loopback bootstrap and 105 to Flint's tool-call parser and grammar backend (Flint, the auth hardening and the media policy are upstream), 156 was added (a ctypes `memfd_create` for the paged-experts host store), and the Inkling 2 DSpark hooks, the split-KV verify kernels and the paged-experts kernel were ported onto upstream's rewrites. Patches 157–164 (2026-12-05) add Qwen4-35B-A3B: the release's `qwen4_moe` names on SGLang's `qwen4_exp`, its processor and reasoning parser without the repo's remote code, a Triton QSA indexer (the torch fallback scored every compressed key), decode-row bf16 GEMV, hyper-connection mix and block-FP8 MoE kernels for gfx1201 (hipBLASLt costs about 40 µs a call inside the decode graph; 22.8 → ~67 tok/s at one request), and the looped adapter (`SGLANG_RDNA4_QWEN4_LOOP_PASSES`). 165 registers the n-gram table at its exact size (the pinned allocator rounded each rank's shard to 16 GiB) and 166 splits the QSA packed decode over the selected tokens (from the 2x RTX 3090 rig). 167 keeps that table on reserved huge pages. Patch 168 (2026-12-08) reads a top-level `enable_thinking: false` as a request to turn thinking off: oh-my-pi sends that field for `--thinking=off`, and the server read the switch from the template kwargs only.
`main` is not tracked; the next rebase targets the next release tag.

| Lane | Patches | Count |
|---|---|---:|
| Core RDNA4 enablement | 001 002 003 008 060 094 119 129 169 | 9 |
| MoE serving and routing | 004 028 031 033 037 066 075 076 078 079 097 116 118 155 156 | 15 |
| Attention and numerics | 011 027 065 077 080 081 084 085 086 087 088 107 108 109 110 111 112 123 125 126 127 130 131 151 152 172 173 175 | 28 |
| AWQ int4 | 006 030 032 041 | 4 |
| FP8 | 005 039 042 044 045 074 082 106 121 122 128 176 | 12 |
| Mamba2 hybrids | 046 047 049 073 114 124 141 154 | 8 |
| Gemma 4 | 023 024 025 026 098 | 5 |
| Inkling 2 | 133 134 135 136 137 138 139 140 143 144 145 146 147 148 149 150 153 174 | 18 |
| Model, parser, and speculative-decode plumbing | 007 015 016 036 040 048 055 056 057 058 062 083 089 090 091 092 093 095 096 100 105 117 120 132 142 168 170 171 | 28 |
| Qwen4 | 157 158 159 160 161 162 163 164 165 166 167 | 11 |

The detailed active index and replay procedure are in [`patches/README.md`](patches/README.md). The
v1.0.0 rebase is validated in [`patches/v100-rebase-2026-12-04.md`](patches/v100-rebase-2026-12-04.md), the
v0.5.23 rebase in [`patches/v0523-rebase-2026-11-15.md`](patches/v0523-rebase-2026-11-15.md), the
v0.5.22 rebase in [`patches/v0522-rebase-2026-10-19.md`](patches/v0522-rebase-2026-10-19.md), the
v0.5.20 rebase in [`patches/v0520-rebase-2026-09-19.md`](patches/v0520-rebase-2026-09-19.md), the
v0.5.18 rebase in [`patches/v0518-rebase-2026-08-29.md`](patches/v0518-rebase-2026-08-29.md), the
v0.5.16 rebase in [`patches/v0516-rebase-2026-07-27.md`](patches/v0516-rebase-2026-07-27.md);
base and North/Laguna validation evidence is recorded in
[`patches/v0515-rebase-2026-07-11.md`](patches/v0515-rebase-2026-07-11.md) and
[`patches/v0515-north-laguna-2026-07-12.md`](patches/v0515-north-laguna-2026-07-12.md).

## Replay requirements

Every patch-series change must pass all three checks:

1. Apply every numeric patch to a pristine v1.0.0 tree with no skipped or failed patches.
2. Compare the result byte-for-byte with the intended serving-tree delta.
3. Confirm that patches cannot be applied a second time (no exceptions since the v0.5.18 rebase; 026 was
   the documented non-unique-anchor exception through v0.5.16).

Run `git diff --check`, relevant unit/GPU tests, and model-level capability checks before treating a
replayed tree as the repository default.

## Patch lifecycle

Keep patches atomic so an upstreamed change can be dropped independently and generic fixes can be proposed
upstream without unrelated RDNA4 code. The `Upstream` column in the active
[`patch index`](patches/README.md#active-patch-index) records the current upstream disposition; re-audit it
against upstream SGLang whenever the base version changes.

## Calibration and pruning

- **llmcompressor 001** replaces fused Qwen3 MoE parameters with per-expert Linear modules so GPTQ can
  calibrate them.
- **REAM 001** avoids unnecessary hidden-activation retention and adds checkpoint recovery for long merges.
- The transformers unfuse shim shared by calibration and pruning is documented in
  [`ream-patches/README.md`](ream-patches/README.md).
