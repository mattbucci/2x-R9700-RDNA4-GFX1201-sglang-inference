# Patch collections

The repository carries **16 active patches across three environments**:

| Collection | Target | Count | Purpose |
|---|---|---:|---|
| [`patches/`](patches/README.md) | SGLang v1.0.1 (`/data/sgl-v101`, `sglang-triton36-v101`) | **14** | RDNA4 serving, model compatibility, correctness, and performance |
| [`llmcompressor-patches/`](llmcompressor-patches/README.md) | llmcompressor calibration environment | **1** | Unfused Qwen3 MoE experts for GPTQ calibration |
| [`ream-patches/`](ream-patches/README.md) | Samsung SAIL REAM clone | **1** | Memory-safe, resumable expert merging |

Tooling files that support REAM/REAP are not counted as patches. Upstream contribution drafts live in
[`patches/upstream-prs/`](patches/upstream-prs/README.md) and are not applied to the serving tree.

## SGLang series

Apply the 14 numeric patches in filename order to pristine SGLang v1.0.1. At the v1.0.1 rebase the series
was squashed from 138 patches into one patch per subsystem or model family. Upstream v1.0.1 ships Inkling 2,
so the local Inkling 2 port is not carried. Patch 014 is the Mistral 5 Nano port.
`main` is not tracked; the next rebase targets the next release tag.

| Patch | Scope |
|---|---|
| 001 `rdna4-core-enablement` | Base HIP compatibility: compile guards, `sgl_kernel` fallbacks, gfx12xx build architecture, load and startup fixes |
| 002 `rdna4-moe-serving` | MoE routing, fused-MoE kernels and configs, W4A16 and MXFP4 experts, block-FP8 decode experts |
| 003 `rdna4-awq-int4` | Native HIP AWQ GEMV kernels and dense AWQ decode dispatch |
| 004 `rdna4-fp8-linear-and-kv` | FP8 linears (Triton GEMM configs, native HIP GEMV and GEMM, fused per-channel fallback) and the FP8 KV cache |
| 005 `rdna4-attention-kernels-and-splitkv-routes` | Triton extend, decode and split-KV verify kernels, the short-turn split-KV route, HIP prefill attention |
| 006 `rdna4-recurrent-hybrids` | Mamba2 and DeltaNet hybrids: kernel fixes, TP layouts, `in_proj_ba` kernels, radix-cache strategy |
| 007 `laguna-cohere-north` | Laguna and Cohere2-MoE (North): cache metadata, norms, tokenizer regex, tool-name recovery |
| 008 `gemma4` | Gemma 4 loading, vision pooler, per-frame batching, unified config, Triton RMSNorm |
| 009 `rdna4-tp-communication` | Custom all-reduce on PCIe-linked cards and BF16 attention sums |
| 010 `flint` | Flint tool-call detector and grammar backend |
| 011 `parsers-and-api` | Tokenizer backend, tool-call recovery, `tool_choice: "none"`, thinking switch, NaN prefill guard |
| 012 `qwen4` | Qwen4-35B-A3B processor, QSA kernels, decode-row kernels, n-gram host table |
| 013 `rdna4-misc-kernels-and-paging` | Paged experts on ROCm, int8 LM-head filter, batch-invariant matmul, DCP validation, looped Qwen3.8 adapter |
| 014 `mistral5-nano` | Mistral 5 Nano model port |

The detailed active index, the former patch numbers and the replay procedure are in
[`patches/README.md`](patches/README.md). The
v1.0.1 rebase and squash is validated in [`patches/v101-rebase-2026-12-21.md`](patches/v101-rebase-2026-12-21.md), the
v1.0.0 rebase in [`patches/v100-rebase-2026-12-04.md`](patches/v100-rebase-2026-12-04.md), the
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

1. Apply every numeric patch to a pristine v1.0.1 tree with no skipped or failed patches.
2. Compare the result byte-for-byte with the intended serving-tree delta.
3. Confirm that patches cannot be applied a second time.

Run `git diff --check`, relevant unit/GPU tests, and model-level capability checks before treating a
replayed tree as the repository default.

## Patch lifecycle

The series is one patch per subsystem or model family. A new change is a new numbered patch after the
series, atomic, so it can be measured, reverted or dropped on its own; a rebase folds it into the patch of its
subsystem. Re-audit the active [`patch index`](patches/README.md#active-patch-index) against upstream SGLang
whenever the base version changes: a hunk upstream has taken is dropped from its patch.

## Calibration and pruning

- **llmcompressor 001** replaces fused Qwen3 MoE parameters with per-expert Linear modules so GPTQ can
  calibrate them.
- **REAM 001** avoids unnecessary hidden-activation retention and adds checkpoint recovery for long merges.
- The transformers unfuse shim shared by calibration and pruning is documented in
  [`ream-patches/README.md`](ream-patches/README.md).
