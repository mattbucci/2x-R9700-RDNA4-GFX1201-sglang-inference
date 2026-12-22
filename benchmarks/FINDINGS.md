# Consolidated findings

Final conclusions from the repository's completed benchmark investigations. Unless a section says
otherwise, measurements used two AMD Radeon AI PRO R9700 GPUs (gfx1201), TP=2, and single-user decode.
The current FP8/256K investigation is the
[2026-07-18 options receipt](fp8-256k-options-r9700-2026-07-18.md). The earlier
[North/Laguna v0.5.15 receipt](north-laguna-v0515-r9700-2026-07-12.md) remains the historical 074–082
campaign and correctness record.

## Decode kernels and launch configuration

### AWQ GEMV scale dtype

The dense-AWQ M=1 GEMV gate required BF16 scales, while shipped checkpoints carried FP16 scales, so the
kernel silently fell back to dequantization plus rocBLAS. Casting scales to the model dtype activated the
HIP GEMV path.

| Model | Before | After | Result |
|---|---:|---:|---:|
| Qwen3.6 27B BF16 | 4.62 | 24.74 tok/s | 5.35× |
| Devstral FP16 | 9.66 | 38.25 tok/s | 3.96× |
| Qwen3.5 27B BF16 | ~14 | 22.83 tok/s | Positive |
| Qwen3-VL 32B BF16 | ~15 | 25.76 tok/s | Positive |

The isolated Devstral down-projection measured 0.157 ms in FP16 and 0.178 ms in BF16, with cosine
similarity 1.0 against unpack-and-dequantize Torch.

### Dense GEMV narrow-N under-population (refuted and reverted)

The same dense HIP GEMV launches `ceil(N/256)` blocks, so narrow-output projections initially appeared
to under-populate the 64 CUs. Grid-level split-K was implemented with FP32 partials and passed cosine
1.00000, but it reached only ~23–35% of roofline on `attn_o` versus ~33–52% for the existing within-block
auto path. The actual cap is per-CU wavefront occupancy plus small-K work; merely adding one-wavefront
blocks made it worse. The change was reverted and deprioritized. Full evidence:
[dense-gemv-narrow-n-splitk-handoff.md](dense-gemv-narrow-n-splitk-handoff.md).

### 256K attention split-KV CU occupancy (fixed — patch 086)

At true 256K, single-user decode is ~85–90% attention (KV-read). The Triton flash-decode was
KV-read-bound at only ~21% of the 1280 GB/s roofline because the decode grid is
`head_groups × num_kv_splits` and the upstream AMD default hard-set `num_kv_splits=16` — ~32 blocks on
gfx1201's 64 CUs (half idle). Raising it to 64 fills the CUs at depth: **2.14× 256K decode**
(14.4→30.7 tok/s, coder-reap-25b; A/B 16/32/48/64 splits → 21/38/46/51% roofline), short context
unregressed. Patch 086; full evidence chain in
[attention-decode-256k-kvsplit.md](attention-decode-256k-kvsplit.md).

Fleet-re-validated 2026-07-14: all 17 servable presets decode coherently at true depth with 086. The
`num_kv_splits` 16-vs-64 A/B showed no split-count regression, but the North recall conclusion from that
campaign is now historical: it predates the checkpoint-correct normalization fix in patch 090.
Receipt: [validation/README.md](validation/README.md).

**Patch 087 (bf16 PV) — a further +21%.** Past 086's 51% roofline, the flash-decode PV still ran in fp32
(`tl.dot(p.to(fp32), v.to(fp32))`), inflating VGPR pressure → low occupancy → poor KV-load latency hiding.
bf16 PV with fp32 accumulate (standard flash-attention) measured **+21% at 256K decode on coder-reap-25b**
(33.2→40.2 tok/s, median of 5), short context +~1%, deep-needle recall unchanged. The gain scales with
depth (128 +0.9%, 8K +2.7%, 202K +21%) as attention's share of decode grows. A/B data:
[validation/pv-precision-ab.json](validation/pv-precision-ab.json); grouped GQA kernel; stacks on 086.
Fleet coherence check (087 live): coder-reap A/B recall unchanged, Laguna recalls @89K, and North's
recall_depth_sweep is identical to its fp32 baseline (100% through 116K, `north-087-recall.json`). A North
`deep_context_probe` hallucination was a probe-format artifact — North fails that 2-needle probe with fp32
too (it is what started experiment #23) — not an 087 regression. Laguna's historical post-087 `auto`
curve was 49.679 / 48.815 / 45.357 / 43.077 / 38.974 tok/s at 62 / 7,403 / 58,785 / 117,512 /
220,277 actual input tokens. The corrected completion-token control agrees within about 1%; the current
native-FP8 result is recorded below. Historical North recall data must be interpreted with the post-090
serving-semantics caveat below.

### FP8 backend and scheduling options

The 2026-07-18 campaign tested the next non-algorithmic options on Laguna:

| Option | Result | Disposition |
|---|---|---|
| Native Triton dense block-FP8 | 73.980 / 71.342 / 65.270 / 55.125 tok/s at 62 / 7.4K / 58.8K / 220K; +47.8% / +45.7% / +44.5% / +36.8% over `auto` | Ship as Laguna default; retain `FP8_GEMM_BACKEND=auto` rollback |
| Grouped attention N16/W4 | −10.2% at 220K | Reject; doubled loop trips dominate lower VGPR |
| Grouped attention N32/W8 | −1.6% at 220K | Reject; keep N32/W4 |
| Overlap schedule | 39.736 versus 39.792 tok/s in controlled hot-prefix runs | Neutral for single-user deep decode; retain opt-in for concurrency tests |
| DCP2 | Not benchmarked: TP2 ranks hold distinct K/V heads | Reject for current GQA models; require a topology fail-fast gate |

The 58.8K backend arms stopped at different lengths (`auto` 20 tokens, Triton 29), so its +44.5% is an
observed completion-token rate rather than a fixed-output isolation. The matching 80-token short and
220K controls independently establish +47.8% and +36.8%.

The initial native-Triton run appeared to regress because the harness counted nonempty SSE text events,
not generated tokens; changed output/parser buffering changed the number of events. Completion-token
accounting and reverse-order fresh boots established the gain above. Comprehensive text scored 35/36
(8/8 code), capabilities and multi-turn tools passed, early-needle recall was 3/3 through 176,624 tokens,
and generation remained coherent at 220,277 tokens.

The detailed profiler, raw runs, synthetic dense-FP8 probes, cache-state controls, and next experiment
order are in [fp8-256k-options-r9700-2026-07-18.md](fp8-256k-options-r9700-2026-07-18.md).

### North serving correctness — patches 090–094

North's historical 1/7 greedy tool-use ladder was a pre-fix incident baseline, not reliable evidence of
model incapacity. The serving audit found five independent correctness/reproducibility defects:

- **090:** the checkpoint declares `rms_norm_eps=1e-6`, but Cohere2-MoE used centered LayerNorm at the
  wrong epsilon. The model now selects RMSNorm when declared and retains centered LayerNorm as the older
  Cohere fallback.
- **091:** North sometimes placed an exposed function name in `tool_call_id` while omitting `tool_name`.
  The parser now performs a narrow exact-name recovery only when both name fields are absent.
- **092:** the OpenAI layer changed `finish_reason=stop` to `tool_calls` before parsing and kept it even
  when parsing returned zero calls. It now restores the original content and finish metadata on failure.
- **093:** Hugging Face's inclusive 4,096-token SWA window is translated to SGLang's exclusive distance
  4,095 in both the layer and backend metadata.
- **094:** deterministic inference could not boot on gfx1201 because the three-stage persistent MM/BMM
  requested up to 98,816 bytes of LDS versus the 65,536-byte limit. HIP now uses two stages (49,664 bytes
  at FP16) while preserving the fixed reduction order; non-HIP platforms retain three stages.

The controls matter. Request `seed` is ignored by stock SGLang unless the server launches with
`--enable-deterministic-inference`; `--random-seed` and selecting the PyTorch sampler alone are not
substitutes. North's checkpoint provides no FP8 KV-cache scales, so forced FP8 KV uses unit scales and is
a quality-risk/performance option rather than the reference quality arm. BF16 KV and strict structural
tags did not independently cure the old failure.

On the fully patched TP2/BF16-KV deterministic server, an equal-token single-turn control produced:

| Rendered prompt tokens | Low-entropy repetition stress | Heterogeneous code/log |
|---:|---:|---:|
| 64,801 | 1/3 exact structured actions | 3/3 |
| 115,806 | 0/3 | 3/3 |

The byte-distinct in-repo `--filler-profile agentic --multi-turn` focused gate then scored 2/3 correct
primaries at both 67,554 and 115,570 actual tokens; every valid primary used the structured tool result
correctly on turn two (4/4). This establishes prompt-profile sensitivity and rejects a monotonic ~120K
tool-use collapse. Receipt: [profile control](quality/north-mini-tooluse-profile-ab-post094-2026-07-19.json).

That profile control is itself superseded and pending re-measurement: its 1/3 at 64,801 counted one
correct action that patch 095 recovers (the model emitted a valid call under a `function` key and the
server dropped it), and the script that produced the receipt was never committed, so it could not be
regenerated. The four remaining low-entropy failures were genuine degeneration and the finding stands
directionally.

The admissible ceiling now comes from the post-095 three-seed ladder, not from that control: North-Mini
passes 21/21 seed-rungs through 245,172 actual tokens and Laguna 21/21 through 245,279, with no clamp,
shortfall, error, or budget-bound rung on either. Neither ship has a measurable agentic ceiling below the
262,144 context limit.

### Laguna native-FP8 KV-split resweep — 64 holds

Patch 086 chose `num_kv_splits=64` on the old dequant+BF16 dense path. Native block-FP8 cut dense work
~45%, making long-context attention a larger share of decode, so the optimum plausibly moved. It did not.
At 197,194 actual prompt tokens with every arm decoding exactly 80 steps: 48 → 52.950 tok/s (−6.0%),
**64 → 56.334**, 128 → 54.869 (−2.6%). No promotion. Receipt:
[laguna-kvsplit-resweep-2026-07-19.json](validation/laguna-kvsplit-resweep-2026-07-19.json).

Three things this cost, all worth keeping:

- **`num_kv_splits` changes generated output.** Five split counts produced five completion lengths
  (64/80/54/72/72) at temperature 0, each internally deterministic across five runs. Reordering the
  flash-decode reduction perturbs numerics enough to move the EOS point, so
  `--enable-deterministic-inference` guarantees reproducibility only *within* a fixed split count.
- **The first sweep was inverted, not merely noisy.** Letting arms stop at their own EOS ranked 80 splits
  best at +7.6%; under equal work it is the worst measured arm. `decode_ab.py` gained `--ignore-eos`
  (kernel isolation only, never a user-facing rate) so an A/B whose change perturbs decode numerics
  compares equal work.
- **80 and 96 splits remain unresolved.** Both rose monotonically across all five runs (45.1% and 57.4%
  spread) and never reached steady state, so their medians are not admissible. Only 48/64/128 converged
  (1.2–2.0% spread) and only those are ranked above.

Output identity across arms was not established: `decode_ab` records a 60-character sample prefix, which
cannot prove two 80-token generations match. A full-output hash is the fix.

### Extend attention has no KV split — the agentic turn tax (open, Laguna)

At depth the dominant single-user cost is no longer decode. A request that appends a short suffix to a
cached prefix — every agentic tool-result turn — runs one extend forward pass whose full-attention layers
each walk the entire cached prefix with almost no parallelism.

The launch grids differ in exactly one dimension. Extend uses
`grid = (batch, head_num, cdiv(max_len_extend, BLOCK_M))` (`extend_attention.py:63`); decode uses
`grid = (batch, cdiv(head_num, …), num_kv_splits)`. On gfx1201 at head_dim 128, `BLOCK_M` is 64, so for a
short suffix the extend grid's third dimension collapses to 1 and ~24 workgroups per rank walk the whole
prefix, while decode splits the same walk 64 ways. The upstream comment at `extend_attention.py:37` states
outright that "each workgroup reads the whole prefix."

Measured on Laguna, extend attention costs ~361 ms/rank against decode attention's ~4.2 ms/rank over the
**same** KV cache — an ~85× gap on identical bytes, so the ratio holds independent of any roofline
assumption. This is separable from decode only because the profiler now attributes kernels per phase;
merging them is what produced the superseded 92.9%-attention record.

The grid analysis predicts that appending 1 token and 64 tokens must cost the same wall time, since
`cdiv(1,64) == cdiv(64,64)`. Confirmed at every depth:

| Cached tokens | TTFT k=1 | TTFT k=64 | TTFT k=512 | Decode ms/token |
|---:|---:|---:|---:|---:|
| 7,404 | 61.3 ms | 68.3 ms | 85.9 ms | 14.32 |
| 29,425 | 123.3 ms | 136.3 ms | 168.0 ms | 14.71 |
| 117,513 | 409.3 ms | 422.3 ms | 486.4 ms | 16.52 |
| 176,588 | **604.6 ms** | **607.7 ms** | 704.2 ms | 17.61 |

A 64-token tool result costs 0.5% more than a single token. The cost is a fixed tax on prefix length:
`TTFT_ms ≈ 32.7 + 3.226 per 1000 cached tokens`, fitting all four depths within 8%. Across that range the
extend tax grew 9.86× while decode TPOT grew only 1.23× — decode scales with depth, extend does not. At
176,588 tokens a tool-result turn waits 605 ms before its first token, the time of 34 decode tokens;
extrapolating the fit to the 262,144 limit gives ~878 ms per turn (not measured).

Decode itself, once separated, is dominated by dense rocBLAS/Tensile GEMM (~38–42% of non-collective GPU
time) rather than attention (~20–28%) — consistent with patch 086 having removed the older
~85–90%-attention regime. That `rocblas_gemm` still leads while `fp8_gemm_runner_backend=triton` and
`triton_fp8_gemm` is only ~7–12% is unexplained and is the next lead.

No fix is implemented or measured. Candidate directions are splitting KV in extend, or routing
small-suffix cache-hit extends through the decode kernel. Receipts:
[decode/extend profile](profiling/laguna-native-decode-profile-2026-07-19.json),
[extend cost curve](profiling/laguna-extend-cost-2026-07-19.json). Only Laguna was profiled; whether
North-Mini's different architecture shows the same collapse is untested.

### HIP graphs on the dense qwen38 FP8 decode path (adopted 2026-09-19)

The inherited "compute-bound at M=1, graphs do not help" verdict for dense DeltaNet presets was measured under
EAGLE3 verify, never on plain decode. The same-server A/B on Qwen3.8-27B-FP8
([receipt](qwen38-27b-fp8/graph-ab-2026-09-19.json), v0.5.18, 3 runs per point, idle CPU) read graphs off→on at
16.9→22.5 (24 tokens), 16.9→22.2 (6.5K), 16.8→21.6 (52K) and 16.0→20.2 tok/s (176K actual input): +26–33%,
temperature-0 outputs byte-identical in a think-off code task and a thinking math task, 5/5 on the capability
probe, capture `bs=[1]` 0.29 GB. The preset runs `--cuda-graph-max-bs-decode 1` since then and the canonical
sweeps on v0.5.20 and v0.5.22 reproduce the curve. The graph policy rule stands — model-specific, evidence
first — with this as the dense-path counter-example. Still open: the gap to the ~25 ms bandwidth floor
(README → Next steps).

### qwen38 no-spec decode gap — the block-FP8 GEMMs own it (attributed 2026-10-31, corrected the same day)

Measured per step at M=1 on a TP=2 rank (`bench_fp8_block_gemm_m1.py`, cold cache): 30.2 ms of block-FP8 GEMM over
13.9 GiB of weights, 77 % of a 640 GB/s roofline, inside a 44.4 ms step; the all-reduce floor is 4.2 ms (128 calls ×
33 µs, eager RCCL over PCIe); lm_head, DeltaNet, norms, attention and the sampler share the remaining ~6 ms. No gfx1201
config file existed for any of the six shapes, and the DeltaNet `in_proj_qkvz` / `out_proj` are replicated per rank by
patch 045 (16384×5120, 5120×6144 — 5.1 of the 13.9 GiB), not TP-split. Two method corrections are part of the finding:
the first version timed one weight copy per shape with per-call sync, so the sub-64 MB shapes were partly served from
the R9700's 64 MB infinity cache (a back-to-back launch on one copy reads at ~1000 GB/s), which made the GEMMs look 64 %
efficient with 11 ms of headroom — the cold number (HIP-graph replay over > 256 MB of rotated copies) is 77 % with ~4 ms;
and it halved the DeltaNet shapes by TP. Profiler notes that shaped the method: HIP-graph replays are invisible to the
torch profiler on ROCm (a short-context capture traces one eager step), the first capture after boot inflated RCCL to
41 % through rank skew, and short kernels inflate (a 40 µs argmax read as 5 ms).
Receipt: [`profiling/qwen38-decode-gap-2026-10-31.md`](profiling/qwen38-decode-gap-2026-10-31.md).

## gfx1201 block-FP8 GEMM configs — adopted as patch 106 (2026-10-31)

The correctness-gated tuner ([R97-L](../experiments/12-fp8-exact-shape-gemm-tuner.md),
`scripts/bench/tune_fp8_block_gemm.py`) swept `BLOCK_SIZE_M ∈ {16, 32, 64, 128}`, `BLOCK_SIZE_N`, `num_warps` and
`waves_per_eu` through the serving entry point for the six per-rank shapes Qwen3.8-27B-FP8 runs (4,260 candidates over
three rounds; 0 numerical failures against an fp32 reference and the default kernel's output; every winner bit-identical
under HIP-graph replay; 0 hangs — the `BLOCK_SIZE_M = 64` hang `fp8_kernel.py` recorded belongs to an older Triton and
the comment is refreshed in patch 005) and emitted one config file per shape keyed at M = 1 / 8 / 64 / 256 / 1024 /
4096. At M=1 the RDNA4 default (`BM16_BN128_w4`) was within 0–20 % of the best and the files take the per-step GEMM from
30.2 to 28.0 ms (83 % of the 640 GB/s roofline); from M=256 up the winners are `BM128_BN64_w4` (wide shapes) and
`BM64_BN128_w4`, 3–6× the default (`gate_up_proj` at M=4096: 35.3 → 5.5 ms, ~133 FP8 TFLOPS). Serving A/B on the same
tree (default files absent vs installed, `ab_fp8_gemm_configs.sh`, 3-run medians): decode +2.7–3.7 % no-spec and
+2.0–3.4 % DSpark at 64 tokens to 197K; cold prefill 2.5× at 7.3K, 2.1× at 58K, 1.5× at 197K on both presets
(197K prompt: 496 → 330 s); `validate_capabilities` 5/5. Not the stock SGLang tuner, which times the unrolled-x4 kernel
the HIP selector never returns and has no gate. **Laguna: null.** Its four dense block-FP8 shapes (0.08 GiB per rank,
0.75 ms of a ~14.5 ms step) gained 14–165 % at the kernel but an order-reversed serving A/B is within ±0.5 % on decode
and prefill at every point; the first A/B's +5–22 % was the day's first cold Laguna boot sitting in the default arm.
Not shipped; the FP8-native-follow-on leg closes as "tuned, no headroom at Laguna's shapes". A/B arms now run in both
orders before a number is read.
Receipt: [`profiling/fp8-block-gemm-tune-qwen38-2026-10-31.md`](profiling/fp8-block-gemm-tune-qwen38-2026-10-31.md).

## Short cache-hit extends through the split-KV verify kernel — patch 107, Laguna only (2026-10-31)

R97-J arm A. A cache-hit turn with ≤ 16 new tokens (template included) now runs its full-attention prefix walk through
the patch-100 split-KV verify kernel instead of `extend_attention_fwd`'s serial per-(sequence, head) walk: on Laguna the
1-token turn went 371 → 163 ms at 105K cached tokens and 523 → 241 ms at 158K (−54 … −56 %), decode and capabilities
unchanged. The kernel gained an `upcast_k` option so its prefix QK matches the extend kernel's gfx1201 numerics
(`dot(q, k.to(bf16))`); with it the route is no worse than the extend path against an fp32 reference at every cell
(both sit at cos ≈ 0.99965 because both cast the softmax weights to the FP8 V dtype — the FP8-cache precision the
serving path already has). Narrow by construction: the verify kernel's 32-row tile never finished compiling on Triton
3.6, so K ≤ 16; and on the hybrid-cache qwen38 the suffix is a chunk-aligned tail recompute of thousands of tokens (the
radix cache hit 0 / 49,152 / 114,688 / 172,032 tokens for 7.4K / 52K / 117K / 176K prompts; a 1-token turn at 176K
costs 10.1 s), so the route cannot fire there. The attribution behind that number is the finding: extend attention
re-reads the prefix KV once per 64-query block **and** once per query head (12 per KV head on qwen38), ~1.4 TFLOPS
effective, in every chunked-prefill step — which read as a bytes problem (197K cold prefill 330 s); the next section
overturns that reading. Receipt: [`profiling/extend-splitkv-route-2026-10-31.md`](profiling/extend-splitkv-route-2026-10-31.md).

## fp8 QK dot in gfx1201 extend attention — patch 108, qwen38 default (2026-11-01)

[R97-Q](../experiments/17-extend-attention-fp8-qk-gfx1201.md). The "12× redundant prefix re-read" attribution above was
wrong in kind: a 128-row tile (half the prefix passes) saved 3 % and 128-wide KV tiles were 1.5× slower, so concurrent
programs already share KV tiles through L2/MALL and `extend_attention_fwd` is compute/latency-bound at ~17 TFLOPS
(~18 % of bf16 WMMA peak) inside the prefix loop. GQA packing was dropped before writing it. The lever is the prefix QK
dot: the gfx1201 branch upcast the FP8 cache K to bf16 (`dot(q, k.to(bf16))`); the fp8 WMMA form every non-RDNA platform
runs (`dot(q.to(fp8), k)`) is 1.6–1.9× faster per layer at K = 512–4096 over 49K–172K prefixes at cos 0.99959 vs 0.99965
against fp32 (max error 3.0 % vs 2.8 % of the output max — both inside the FP8-cache regime, where the softmax weights are
already cast to fp8 for PV). Same-session serving A/B on the no-spec `qwen38` server: cold prefill 47.2 → 40.8 s at 58K
(−13.5 %) and **332 → 211 s at 197K (−36 %)**, 1-token cache-hit turn 3.08 → 2.20 s at 52K and **10.1 → 5.7 s at 176K**,
decode untouched, natural-haystack needle grid 32K / 131K / 197K × 0.1 / 0.5 / 0.9 **9/9 on both arms**, capabilities
5/5; confirmed on the DSpark (default) preset with the arms in the reverse order: 48.2 → 41.2 s at 58K, 320 → 213 s at 197K,
needle 6/6 on both arms, capabilities 5/5. Shipped as patch 108 (`SGLANG_EXTEND_FP8_QK`, plus a `SGLANG_EXTEND_TILE` sweep hook), default-on for `qwen38` in
`launch.sh` (`EXTEND_FP8_QK=0` restores the upcast); the other FP8-cache presets stay opt-in until each runs its own
needle A/B. Receipt: [`profiling/extend-attention-fp8qk-qwen38-2026-10-31.md`](profiling/extend-attention-fp8qk-qwen38-2026-10-31.md).

**Reasoning-at-depth gate (2026-11-02).** After the 3090's W4A8 sweep showed a needle grid passing where reasoning had
collapsed (CROSS-TEAM 2026-11-02), patch 108 was re-gated with the ported `probe_256k_quality.py` (multikey retrieval,
3-step variable chain, aggregation; identical instances per length) on the no-spec `qwen38`, `EXTEND_FP8_QK=0` vs `1`,
same session: **9/9 vs 9/9** at 32,904 / 131,079 / 199,917 actual tokens
([off](quality/quality256k-qwen38-nospec-fp8qk-off-2026-11-02.json),
[on](quality/quality256k-qwen38-nospec-fp8qk-on-2026-11-02.json)). The fp8 QK dot keeps its default; every
future activation-numerics lever gets this probe, not the needle alone.

**Flint (2026-11-02, shipped).** Same gate plus the reasoning probe ([receipt](profiling/extend-fp8qk-flint-2026-11-02.md)):
cold prefill 17.5 → 10.5 s at 58K and 146 → 65 s at 197K (−40 % / −55 %), 1-token turns unchanged (routed), natural
needle 5/6 on both arms (the same 32K @ 0.1 cell runs to the thinking cap on both), reasoning probe identical cell by cell
on both arms (vartrack + aggregate pass at 32K; multikey fails at 32K and all three at 131K — Flint's own behaviour on the
probe's repetitive filler, now a recorded Flint quality finding), text probes 3/3. `flint` exports `SGLANG_EXTEND_FP8_QK=1`.

**North-Mini Code (2026-11-02, held for the user).** Prefill 15.6 → 9.9 s at 58K and 131 → 61 s at 197K, 1-token turns
241 → 141 ms at 52K and 425 → 237 ms at 104K (no route on this preset), caps 3/3, reasoning probe 0 % on both arms (the
model does not solve the probe's tasks on its filler even at 32K). The needle grid is 3/6 on both arms but swaps a cell:
fp8 QK gains 32K @ 0.5 (default ran to the thinking cap) and **loses 32K @ 0.9 with a terminated answer that did not see
the needle** — a retrieval miss, not a cap flip, so it is a quality trade for the user
([receipt](profiling/extend-fp8qk-north-mini-2026-11-02.md)). Not shipped.

**Nemotron-3-Nano-Omni (2026-11-02, shipped).** Cold prefill 15.2–16.7 → 5.9–6.0 s at 58K and 72–86 → 32.5 s at 197K
(−60 %), 1-token turns 158 → 108 ms at 52K and 261 → 188 ms at 104K, natural needle 5/6 on both arms (the same cell wrong
on both), reasoning probe identical on both arms (3/3 at 36K actual, 0/3 at 143K), caps 5/5
([receipt](profiling/extend-fp8qk-nemotron-omni-2026-11-02.md)). `nemotron-omni` exports `SGLANG_EXTEND_FP8_QK=1`.

**Qwen3.6-27B AWQ (2026-11-02, shipped) and Gemma 4 26B-A4B (not measurable).** qwen36-27b: cold prefill 56.1 → 49.6 s at
58K and 357 → 240 s at 197K (−12 % / −33 %; the AWQ GEMV owns most of this preset's prefill), turns unchanged (routed),
needle 6/6 and reasoning probe 6/6 on both arms, caps 5/5 ([receipt](profiling/extend-fp8qk-qwen36-27b-2026-11-02.md));
`qwen36-27b` exports `SGLANG_EXTEND_FP8_QK=1`. gemma4 serves a 16K context, so the depth cells cannot run; only the 7.3K
prefill moved (−20 %) and the preset is unchanged.

**Qwen3.6-35B-A3B AWQ (2026-11-02, shipped).** Cold prefill 15.4 → 12.8 s at 58K and 117 → 73.5 s at 197K (−17 % /
−37 %), turns unchanged (routed), needle 6/6 and reasoning probe 6/6 on both arms, caps 5/5
([receipt](profiling/extend-fp8qk-qwen36-moe-2026-11-02.md)); `qwen36-moe` exports `SGLANG_EXTEND_FP8_QK=1`.

**Qwen3.5-27B AWQ (2026-11-02, shipped).** Cold prefill 56.1 → 49.6 s at 58K and 361 → 241 s at 197K (−12 % / −33 %),
turns unchanged (routed), needle 3/6 → 4/6 with every miss a thinking-cap cell (same 131K cells on both arms), reasoning
probe 6/6 on both, caps pass ([receipt](profiling/extend-fp8qk-qwen35-2026-11-02.md)); `qwen35` exports `SGLANG_EXTEND_FP8_QK=1`.

**Qwen3.5-35B-A3B REAP AWQ (2026-11-02, held for the user — issue #38).** Prefill 15.4 → 12.8 s at 58K and 119 → 73.5 s at
197K, turns unchanged, needle 6/6 on both arms, caps pass, but the reasoning probe's multikey task (three planted codes)
fails at both 32K and 131K under fp8 QK while the default solves all six cells
([receipts](profiling/extend-fp8qk-qwen35-moe-2026-11-02/)). Not shipped. **coder-30b (32K) and devstral (131K)** cannot
hold the depth cells — not measurable. **coder-reap-25b: incomplete** — the default arm's server died in a GPU hang + reset on
07:00.0 during its second 58K cold prefill ([incident](validation/gpu-hang-2026-11-02.json)); the fp8 arm then ran the whole
gate on the reset card (58K 17.3 s, 197K 155 s, needle 6/6, probe 6/6), so the pair has no default control and is re-run
before any decision.

**Devstral-Small-2 AWQ (2026-11-02, shipped).** Cold prefill 47.0 → 31.2 s at 58K and 394 → 188 s at 197K (−34 % / −52 %);
no route on this preset, so the 1-token cache-hit turn also falls 539 → 272 ms at 52K and 954 → 438 ms at 104K; needle 6/6
and reasoning probe identical cell by cell on both arms, capability probe equal
([receipt](profiling/extend-fp8qk-devstral2-2026-11-02.md)); `devstral2` exports `SGLANG_EXTEND_FP8_QK=1`. With this the fp8
QK pass covers every preset that can run the depth gate: on by default for qwen38, flint, nemotron-omni, qwen36-27b,
qwen36-moe, qwen35 and devstral2; held for the user on north-mini (#36) and qwen35-moe (#38); coder-reap-25b incomplete
(GPU hang); coder-30b, devstral and gemma4 cannot hold the depth cells.

## 3090 tokenizer-side turn ports (incremental tokenizer, lazy decode-back) — null here (2026-11-02)

The 3090's patch 072 (exact incremental tokenization of append-only prompts + lazy prompt decode-back on multimodal-flagged
models; 364 → 92 ms on their qwen38 turn at 197K) applies cleanly to v0.5.22 and was gated on our shipped qwen38 preset,
same session, four arms ([receipt](profiling/tokenizer-port-2026-11-02.md)): baseline 108 / 132 / 162 ms for a 1-token
turn at 52K / 104K / 176K, lazy decode-back 108 / 133 / 161, incremental + verify 108 / 131 / 163, incremental without
verify 163 at 176K — no change at any depth; exactness 0 mismatches served and in an offline fuzz on four tokenizers;
caps 5/5. py-spy on the tokenizer manager during the 176K turns: 17 non-idle samples in 300 s (~14 ms of a 163 ms turn).
Our turn is GPU/scheduler time, so both changes are reverted (issue #35 null); the next lever for the turn is the
non-routed layers' extend path / small-extend HIP-graph capture, not the tokenizer.

## Prefill HIP graph for small extends (3090 recipe) — null on qwen38 (2026-11-02)

The breakable prefill-graph backend captures on gfx1201 (8–128 tokens, 1.0 GB, pool unchanged) but a 1-token agentic
turn reads 115 / 130 / 159 ms with it against 107 / 133 / 163 without at 52K / 104K / 176K cached (64-token 171 / 216 /
268 vs 159 / 216 / 264), needle across a turn 6/6 and caps 5/5 on every arm; a first graph arm that read 151 / 147 / 170
was a slow boot and is discarded ([receipt](profiling/prefill-graph-qwen38-2026-11-02.md)). Not adopted: once the
split-KV route serves the full-attention layers the short extend is no longer launch-bound here; the 3090's 2× came off a
launch-bound flashinfer extend.

## Split-KV verify stage 1: tile sweep at the 64-row chunk — default stays (2026-11-02)

Six `(BLOCK_N, warps)` configurations for the prefix split-KV stage at K = 1 / 16 / 64 on qwen38 and Laguna
([receipt](profiling/verify-stage1-tile-2026-11-02.md)): 8 warps halve throughput on both shapes, `BLOCK_N` 64 is
+23–33 % on head_dim 256, `BLOCK_N` 16 wins only Laguna's 64-row chunk (−5 to −8 %) and costs its K = 1 cells +2–3 %.
`(32, 4)` stays. The 64-row chunk's 1.6–2.6× over the 16-row tile is the tile's own QK/PV work; the route kernel's
launch-configuration sweeps (warps, streaming, stage-1 tile) are exhausted.

## Split-KV verify combine stage: register streaming — null (2026-11-02)

A combine kernel with bf16 QK inputs and the value dimension streamed in 1 / 2 / 4 slices removes the 64-row chunk's spills
(qwen38 952 → 183, Laguna 374 → 125) with numerics identical to the printed digit, but per layer it is +1–4 % on every
K = 1 / 16 cell (the DSpark verify step, 1-token turns) and on every Laguna cell, winning only qwen38's 64-row chunk at an
8K prefix (−28 %) ([receipt](profiling/verify-combine-stream-2026-11-02.md)). Not shipped; the spills were never the cost.
The 64-row chunk's 1.6–2.6× over the 16-row tile is all stage 1 (4× the QK/PV work per KV block under the head_dim-keyed
`(BLOCK_N 32, 4 warps)` tile) — a stage-1 tile sweep at `L_EXT` 64 is the follow-up.

## Split-KV verify combine stage: 8 warps — patch 111 (2026-11-02)

The patch 109 combine kernel still spilled 346 / 2,156 registers at L_EXT 16 / 64 on qwen38 and 56 / 990 on Laguna
with 4 warps. A 4 / 8 / 16 warp sweep ([receipt](profiling/verify-combine-warps-2026-11-02.md)) at prefixes 8K / 58K /
197K and K = 1 / 16 / 64: 8 warps → 56 / 952 (qwen38) and 0 / 374 (Laguna) spills, numerics identical to every printed
digit, the 64-row route chunk 2× cheaper per layer on Laguna (407 → 188 µs at 8K, 1,092 → 929 at 58K) and −12 % on
qwen38 at 8K, the 16-row tile (DSpark verify, 1-token turns) within ±1 %, qwen38's first-launch scratch reserve 52 →
4 MB; 16 warps removes a few more spills but costs 8–15 % at 16 rows on qwen38. Serving gate on Laguna (order
default → 8 → default, warmed; the first default arm was a 4× slow boot and is discarded): 1 / 64 / 128-token turns
106 / 119 / 126 → 112 / 120 / 122 ms at 52K and 152 / 179 / 214 → 155 / 176 / 203 ms at 105K — neutral within ±5 %,
as expected for a stage that is microseconds of the turn. Shipped as patch 111 (default 8, `SGLANG_SPLITKV_COMBINE_WARPS`
overrides) on the kernel-level evidence; the remaining 64-row spills on qwen38 are the [64, 256] fp32 tiles themselves
and would need Dv streamed in halves.

## Flint on the split-KV turn route: learned sinks forwarded — patch 112 (2026-11-02)

Patch 107's dispatch excluded layers that pass `sinks`, so Flint's 14 full-attention layers never took the route even
after patch 109 taught the combine stage the sink term. Patch 112 lifts the exclusion and forwards `sinks` into
`verify_splitkv_fwd` (`can_handle` validates a `[H_Q]` tensor; the 35 SWA layers still fall back). Kernel gate on the
Flint shape with sinks and 64-row chunks, served (`upcast_k`) numerics: 8 of 9 cells inside the fp32-reference gate, the
ninth 1e-6 under the cosine floor (noise class, not a sink defect); 8.7–17.8× the extend kernel per layer. Serving,
order-controlled and warmed ([receipt](profiling/flint-sinks-route-2026-11-02.md)): **1-token agentic turn 237 → 128 ms
at 52K and 443 → 201 ms at 104K cached (−46 % / −55 %)**, 64 / 256-token turns the same, natural needle 6/6 with
identical outputs on both arms, text probes 3/3. Two earlier pairs were invalid (the driver set a launcher variable the
`flint` block does not read, so both arms ran route-off — recorded in the receipt as the control and as a driver rule).
`flint` now exports `SGLANG_EXTEND_SPLITKV_MAX_TOKENS=256`.

## DSpark verify kernel: UPCAST_K A/B — default fp8 dot stays (2026-11-02)

`SGLANG_SPLITKV_UPCAST_K=1` (bf16-upcast K in the verify QK dot) vs the default fp8 WMMA dot on the vendor `qwen38`
DSpark preset, same session, order default → upcast → default, `--ignore-eos` ([receipt](profiling/verify-upcastk-ab-2026-11-02.md)):
upcast 48.4 / 37.7 / 30.5 / 22.3 vs default 44.1–45.0 / 35.4–35.8 / 33.9–35.5 / 28.8–29.0 tok/s at 24 / 7.3K / 58K /
197K; accept length 2.94 vs 2.85. +3 % acceptance for a verify cost that grows with the prefix: +6–9 % at short
context, −12 % at 58K, −23 % at 197K. Default stays; a prefix-length switch would only help short-context decode.

## Split-KV verify combine stage v2 — patch 109 (2026-11-01)

The 3090 found two defects in the shared `verify_splitkv.py` while widening its route to Gemma 4: the one-warp combine
kernel held a `[N_SPLITS, L_EXT, Dv]` fp32 tile plus two `[L_EXT, L_EXT, D]` broadcast products in registers (3 KB of
spills per thread, a 1.3 GB first-launch reserve on CUDA), and `__call__` dropped `sinks` so the kernel's sink path never
ran. Both reproduce on gfx1201 in kind: 1,989 spills at head_dim 256 (no VRAM reserve — HIP allocates scratch per
dispatch). Their v2 (splits streamed one tile at a time, fp32-exact `tl.dot` for the draft block at the 16-row tile, 4
warps, sinks forwarded) ports unchanged: numerics identical to 7 digits in every harness cell, spills 346 / 56
(qwen38 / Laguna), the split-KV path 2.1–3.7× faster per layer at an 8K prefix and +3–27 % at depth, where stage 1
dominates. Same-session DSpark qwen38 decode (canonical 3-run think-off): **36.7 / 51.3 / 41.0 / 29.9 → 44.3 / 51.0 / 45.2 /
33.1 tok/s at 24 / 7.3K / 58K / 197K**, accept length unchanged (3.6), capabilities 5/5 — the combine stage was ~4 ms of
every verify step. Sinks pass the route gate 4/4 (Laguna shapes, `upcast_k`), so patch 107's "no sinks" exclusion can be
lifted for Flint after a serving measurement. Receipt:
[`profiling/verify-splitkv-combine-v2-2026-11-01.md`](profiling/verify-splitkv-combine-v2-2026-11-01.md).

## Hybrid-cache checkpoint granularity: qwen38 turns recomputed the 8K chunk tail — `extra_buffer` (2026-11-01)

[R97-R](../experiments/18-hybrid-cache-checkpoint-granularity.md). The chunk-aligned cache hits behind the qwen38 turn tax
were not the harness's doing: an agentic-shaped turn (history replay + new user message) paid exactly the same
(3.65 s at 6.6K — the whole prompt — 2.2 / 6.8 / 5.7 s at 52K / 104K / 176K). Under the HIP default `no_buffer` (patch
073) a Mamba state exists only at chunk ends, at prompt end and at finish, `mamba_track_interval` is an `extra_buffer`-only
decode knob, and the Qwen3 chat template renders a history turn's `<think>\n` as one `\n\n` token, so every follow-up
diverges one token before the primed prompt end and the prompt-end state is never reusable. `--mamba-radix-cache-strategy
extra_buffer` (64-token FLA grid; overlap scheduling comes on with it) takes the 1-token turn to **0.11 / 0.28 / 0.52 /
0.82 s** no-spec and 0.14 / 0.29 / 0.83 s on DSpark, cached 6,528 / 51,776 / 104,384 / 175,744 tokens; needle grids 6/6
single-message and 6/6 across a turn boundary on both presets (`scripts/eval/multiturn_needle_probe.py`, new),
capabilities 5/5, pools unchanged. Restored states are not bit-identical to a cold forward on either strategy (late
greedy paraphrase flips at 52K; `no_buffer`'s own agentic turn shows the same), hit-vs-hit is always identical — noise
class, not a quality trade. Decode, order-controlled and equal-length: cold runs equal or better (45.0 / 33.0 / 31.0 vs 44.2 / 32.3 / 26.6 tok/s at
24 / 58K / 197K on DSpark), cache-hit runs ±18 % with the generated content, so no decode delta is claimed. Shipped as a `qwen38` preset change (`MAMBA_CACHE_STRATEGY=no_buffer`
reverts). Fleet roll-out the same day under the same gates ([fleet receipt](profiling/hybrid-cache-extra-buffer-fleet-2026-11-01.md)):
qwen36-27b (1-token turn 4.8 / 3.5 / 11.4 s → 0.28 / 0.75 / 1.34 s, needle 12/12) and qwen36-moe (1.10 / 1.05 / 3.89 s →
0.10 / 0.47 / 0.90 s, needle 12/12) shipped; qwen35 (6.5 / 4.4 / 11.7 s → 0.28 / 0.77 / 1.38 s) and qwen35-moe
(1.3 / 1.1 / 3.9 s → 0.10 / 0.47 / 0.92 s) shipped on the user's call the same day — their single-message grids are
identical and their across-turn cells shuffle through the thinking cap on both arms, which the user judged a
reasoning-length flip rather than a quality trade. Preset boot gates (2026-11-02, first boot of the day, strategy
`extra_buffer` in the server args, cached tokens = the full primed prefix): qwen35 1-token turn 327 / 996 ms at
6.5K / 52K, caps 5/5; qwen35-moe 95 / 482 ms, caps 5/5
([qwen35](profiling/hybrid-cache-extra-buffer-gate-qwen35-2026-11-02.json),
[qwen35-moe](profiling/hybrid-cache-extra-buffer-gate-qwen35-moe-2026-11-02.json)); coder-next-ream null — its
template has no think block, so the prompt-end snapshot already hits under `no_buffer`. Receipts:
[`profiling/hybrid-cache-extra-buffer-qwen38-2026-11-01.md`](profiling/hybrid-cache-extra-buffer-qwen38-2026-11-01.md),
[`profiling/hybrid-cache-turn-granularity-qwen38-2026-11-01.json`](profiling/hybrid-cache-turn-granularity-qwen38-2026-11-01.json).

**Nemotron-3-Nano-Omni (2026-11-02, patch 114).** Its 1-token cache-hit turn read 800 / 443 / 1,441 / 544 / 1,204 / 874 /
779 / 585 ms at 53K–132K with cached tokens on 4,096-token chunk boundaries ([receipt](profiling/nemotron-turn-depth-2026-11-02.json)).
Root cause (found by the 3090, confirmed here): the architecture name `NemotronH_Nano_Omni_Reasoning_V3` was missing from
the Mamba radix-cache lists, so `uses_mamba_radix_cache` resolved False and the strategy knob was ignored. With the name
added (patch 114), same session: `no_buffer` 231 / 666 / 1,015 ms at 6.6K / 52K / 105K (tails of 2.4–4K tokens still
recomputed, as on qwen38 under `no_buffer`) vs **`extra_buffer` 144 / 256 ms at 52K / 105K** with the cached prefix equal
to the full prompt (tails 35–107 tokens); needle 5/6 single-message on both arms (the same 131K @ 0.9 cell with the same
output) and 6/6 across a turn on both, caps 5/5 ([no_buffer](profiling/hybrid-cache-extra-buffer-nemotron-no_buffer-2026-11-02.json),
[extra_buffer](profiling/hybrid-cache-extra-buffer-nemotron-extra_buffer-2026-11-02.json)). The `nemotron-omni` preset
runs `extra_buffer`; the 6.6K extra_buffer cell (433 ms) is first-use compile pollution (no warm-up pass in this driver).
**Suspended the same day:** the 3090 reports the restored Mamba2 state under `extra_buffer` diverging from a fresh prefill
in 8 of 12 greedy cells on this model (hit-vs-fresh, often within the first 4–57 characters; fresh-vs-fresh byte-identical)
with a SWE-bench smoke loss — a defect none of the single-turn gates above can see. `nemotron-omni` is back on `no_buffer`
(patch 114 stays: it only makes the knob work) until `cache_hit_determinism_probe.py` on both strategies here decides it.
**Decided (2026-11-02): `no_buffer` stays.** The 3090's `cache_hit_consistency.py` (ported; hit vs fresh judged against a
fresh-vs-fresh floor, first-token top-5 logprob deltas; 32K / 131K × 3 document cells) on nemotron-omni here:
`extra_buffer` **11 of 12** hit comparisons worse than the floor, single-turn full hits diverging from the 1st–29th
character, first-token Δlogp 0.4–4.4 nats; `no_buffer` 6 of 12 — every single-turn full hit exact (Δlogp 0.0), every
agentic follow-up (22–2,082-token tail re-prefilled on the restored finish state) moved 0.5–2.75 nats
([extra_buffer](quality/cache-hit-consistency-nemotron-omni-extra_buffer-2026-11-02.json),
[no_buffer](quality/cache-hit-consistency-nemotron-omni-no_buffer-2026-11-02.json)). The 3090 sees the same shape on both
hybrids (qwen38 6/12 to 2.0 nats, nemotron 8/12 to 2.9) and filed it as their issue #10: prefilling a tail on top of a
restored recurrent state moves the distribution, restoring and decoding a token does not. Our nemotron extra_buffer arm is
the worst class in the fleet (11/12, 4.4 nats), so the 666 → 144 ms turn gain is not taken; `qwen38`'s extra_buffer (the
production reference, same class as the 3090's 6/12) stands, and the chunked GDN / Mamba2 prefill with a non-zero initial
state is the open stack item (issue #37 here).
**qwen38 control (2026-11-02, shipped DSpark preset, extra_buffer):** 8 of 12 hit comparisons beyond the floor,
first-token Δlogp ≤ 1.18 nats, 2 of them diverging inside the first 30 characters, the rest after 76–496 characters of
agreement ([receipt](quality/cache-hit-consistency-qwen38-dspark-extra_buffer-2026-11-02.json)) — the 3090's class (6/12,
≤ 2.0 nats), a quarter of Nemotron's deltas. qwen38's default stands; this number is the reference any cache-restore change
on the flagship is read against.

## Split-KV route widened to 64-row chunks — patch 110 (2026-11-01)

Patch 109's combine rewrite unblocked the 32- and 64-row verify tiles (seconds to compile; 128 still stalls), so patch 107's
≤ 16-token route became a chunked route: new tokens run in consecutive 64-row chunks, each attending to the prefix plus the
new tokens before it (already in the KV pool) and causally within itself, in the extend kernel's own QK numerics class (fp8
QK where patch 108 is on). Kernel level, 22/22 cells within the extend kernel's error: qwen38's 113-token tail 45.0 → 23.9
ms/layer at 197K, Laguna 128 new tokens 30.0 → 8.7 ms/layer at 158K. Serving, warmed and same-session: qwen38 agentic
turns with 1 / 64 / 256 new tokens **231 / 265 / 307 → 109 / 165 / 255 ms at 52K** and **600 / 625 / 643 → 168 / 275 /
363 ms at 176K** cached (neutral at 6.5K), needle across a turn boundary 6/6, capabilities 5/5, decode unchanged; Laguna
16 / 64 / 128-token turns 307 / 307 / 335 → 146 / 158 / 187 ms at 94K and 471 / 473 / 496 → 215 / 229 / 272 ms at 142K.
With R97-R the qwen38 1-token turn at 176K went 10.1 s → 0.17–0.35 s over the day. Enabled for `qwen38` and `laguna`
(`EXTEND_SPLITKV_MAX=0` disables). Receipt:
[`profiling/extend-splitkv-route-wide-2026-11-01.md`](profiling/extend-splitkv-route-wide-2026-11-01.md).

**qwen35 and qwen35-moe (2026-11-02, after both moved to `extra_buffer`).** Same gate (route off vs 256 / 64-row
chunks, warm-up pass then measured pass, same session): qwen35 1-token turn 681 → 270 ms at 52K and 1,218 → 259 ms at
104K (2.5× / 4.7×), 64 / 256-token turns 1.8–2.5×; qwen35-moe 410 → 76 ms at 52K and 805 → 72 ms at 104K (5.4× / 11×),
64 / 256-token turns 3.3–5×. Capabilities 5/5 on both; the across-turn needle grid shuffles through the 2,048-token
thinking cap on both arms (qwen35 4/6 → 5/6, qwen35-moe 2/6 → 2/6, every miss `finish=length`), the flip class the
user accepted for these presets. Route enabled on both ([qwen35](profiling/extend-splitkv-route-qwen35-route-256-2026-11-02.json),
[qwen35-moe](profiling/extend-splitkv-route-qwen35-moe-route-256-2026-11-02.json); route-off controls beside them).

## Flint A/Bs: FP8 KV recommended, NGRAM / SWA ratio / BF16 attention sum closed (2026-11-01)

Same-session arms on the Flint FP8 preset ([receipt](profiling/flint-ab-2026-11-01.md)). NGRAM speculation (8 drafts)
reads 105 / 79 tok/s on the repetitive `decode_ab` prompt at 14 / 7.3K but 35 / 26 at 58K / 117K against 40 / 36 no-spec,
and **26 / 25 vs 41 / 40 tok/s on copy-heavy decode** (accept length 1.4–2.0): Flint's learned sinks keep NGRAM's tree
verify on the stock kernel, so it stays off. `--swa-full-tokens-ratio 0.10` only moves pool tokens from the full-attention
layers (525K → 441K) to the SWA layers (10.5K → 44K) at equal speed; 0.02 stays. The `PLAIN_ADD_BF16_SUM` opt-out is null
(±2 % across an order-controlled triple, outputs byte-identical; reverted). **FP8 KV** (`KV_DTYPE=fp8_e4m3`): decode 44.3 /
43.3 / 41.4 / 39.2 vs 43.3 / 42.4 / 39.6 / 36.3 tok/s, pools 1,050,610 / 21,012 vs 525,305 / 10,506 tokens, natural needle
on the receipt's exact cells 11/12 vs bf16's 10/12 (32K @ 0.9 gained; at 243,481 tokens 0.1 gained and 0.5 lost — the soft
edge the first-boot receipt describes). Adopted as the Flint preset default on the user's call (2026-11-01;
`KV_DTYPE=auto` restores bf16 KV). Fleet-table re-measure under the new default (2026-11-02, 3-run medians,
[receipt](flint-fp8/decode-fp8kv-default-2026-11-02.json)): **44.2 / 43.6 / 40.7 / 37.9 / 37.5 tok/s at 14 / 7.3K /
58K / 117K / 219K** input (bf16 KV read 43.7 / 42.9 / 39.9 / 37.3 / 34.2), pools 1,050,610 / 21,012 tokens, text
probes 3/3 (vision / video are not supported by the model).

## Flint + DFlash2 drafter: 1.3–2.4× decode, adopted for the SWE-bench cell on the user's call (2026-11-09)

Inco AI's [Flint-DFlash2](https://huggingface.co/incoai/Flint-DFlash2) (0.4B block-diffusion drafter, block 8, Apache-2.0)
runs on this tree with `--speculative-algorithm DFLASH --speculative-draft-model-path /data/models/Flint-DFlash2
--speculative-draft-model-quantization unquant` (the draft inherits the target's `compressed-tensors` method otherwise and
its config constructor fails); Flint inherits the EAGLE3 hidden-state capture, the draft runs on the triton backend with its
own graphs, pool 574,683 vs 1,050,610 tokens. Same session, DFlash2 then no-spec ([receipts](profiling/flint-dflash-2026-11-09/)):

| input tokens | no-spec tok/s | DFlash2 tok/s | ratio |
|---:|---:|---:|---:|
| 14 | 43.6 | 103.4 | 2.37× |
| 7,321 | 43.0 | 74.4 | 1.73× |
| 58,473 | 41.1 | 66.4 | 1.61× |
| 197,315 | 37.8 | 50.9 | 1.34× |
| copy-heavy 27K prompt, server-side | 37.2 | 72.4 | 1.95× |

Accept length 3.5–3.7 mean (1.8–7.3 per batch); capabilities 3/3; the selector runs the torch.topk fallback (no flashinfer).
**Lossless holds against the verify path, not against the decode path.** Greedy 400-token probes: 4/6 byte-identical to
no-spec; the two that diverge (and three more in a logprob rerun) flip the top-2 at a position where the no-spec decode path
has a 0.19–0.45 nat margin and the DFlash2 verify path has the reverse order by 0.02–0.38 nats
([margins](profiling/flint-dflash-2026-11-09/margin-needle-summary.json)). The shift is the same with the fp8 QK dot
(patch 108) off, so it is the extend/verify kernel path versus the flash-decode path of the same target — a gap the no-spec
server already carries for the first token of every turn. Needle: 7/9 on the fp8kv cells (32K @ 0.9 runs to the 2,048 cap
on both arms today; 131K @ 0.1 flipped to the cap twice under DFlash2 with fp8 QK on, found with it off), 197K @ 0.5 found.
Which path is closer to the bf16 reference is open (RAD-9 scope: bf16-KV no-spec reference at the divergence positions).
Adopted for the Flint SWE-bench cell (`RUN_TAG v5-dflash`, preset otherwise unchanged) on the user's call, so the cell
measures the end-to-end effect; the `flint` preset default stays no-spec until that cell and the reference test are in.

## Flint fused-MoE config tune: +1.2–1.5 % decode, shipped as patch 118 (2026-11-09)

Flint's boot log reported the default fused-MoE Triton config: the per-channel FP8 E=256/N=256 file for R9700 did not
exist (Laguna's identical shape was tuned only for block scale). The stock tuner needed patch 116 (Flint architecture,
moved `fp8_dtype` import) and an in-process `ray` stand-in; it ran a 576-config RDNA4 space (num_stages 0/2, BM 16–128,
BK 64–256, BN 32–256, 2–8 warps) at 13 batch sizes in 40 min and writes the gate-up config only. Same-session triple
tuned → default → tuned ([receipts](profiling/flint-moe-config-2026-11-09/)): decode 44.2 / 43.5 / 42.3 / 38.4 and
44.1 / 43.5 / 42.2 / 38.2 vs default 43.5 / 42.8 / 41.7 / 37.9 tok/s at 14 / 7.3K / 58K / 197K, both tuned arms above
default at every depth and outside the within-arm spread; cold prefill 5.4–5.6K / 3.06K tok/s at 7.3K / 58K on all
three arms; text capabilities 3/3. Small, consistent, zero-risk: shipped. The down GEMM still runs the default config;
the separate tuner needs captured router outputs (a dump hook plus `tuning_fused_moe_triton_sep.py`) and is the
follow-up if Flint MoE time matters after the all-reduce item.

## Qwopus3.8-27B-Coder-Flash: local block-FP8 build in the vendor layout (2026-11-02)

Jackrong's coding/agentic SFT of Qwen3.8-27B (BF16 only, 55.6 GB) is built with
[`quantize_fp8_block.py`](../scripts/quantize/quantize_fp8_block.py) — 128×128 block e4m3 + bf16 `weight_scale_inv`,
the vendor Qwen3.8-27B-FP8 module choice (the vendor block-quantizes DeltaNet `in_proj_qkv` / `in_proj_z` /
`out_proj`; the per-channel "in_proj stays BF16" rule does not apply to the block grid) — and served through the
`qwen38` preset with `MODEL=`. Receipt: [`qwopus38-27b-coder-flash-fp8/`](qwopus38-27b-coder-flash-fp8/README.md).
Build: 1,606 tensors with zero key / dtype / shape differences from the vendor file, relative RMS dequant error
0.0265 uniform. Gate: capabilities 5/5 (vision + video kept), needle 6/6 at 32K / 131K, no-spec decode 23.2 / 22.8 /
21.9 / 20.4 tok/s at 24 / 7.3K / 58K / 197K — identical to the vendor's 23.0 / 22.5 / 21.8 / 20.2. Quality (no-think MC,
chat HumanEval): MMLU 0.860, LAB-Bench 0.408, HumanEval 30/30, within noise of the base (0.842 / 0.423). DSpark on the
fine-tune (order-controlled `--ignore-eos` pair, vendor → Qwopus → vendor): equal at 24 and 7.3K, inside the vendor's
own order spread at 58K, **−15 % at 197K** (accept length 2.70 vs 2.85) — the base-trained speculator loses some
acceptance on the fine-tune at depth. No preset yet (user decision; the card's agentic claims need a scaffold run).
`--ignore-eos` rows are not comparable with the README's EOS-terminated canonical sweep: forcing past EOS drops the
vendor itself to 35 / 36 / 29 tok/s at 7.3K / 58K / 197K.

**SWE-bench Lite, oh-my-pi lane, v5 harness (rolled 2026-11-02 → 05, 65 h 30 m wall):** **181 / 300 resolved
(60.3 %)**, 287 patches applied, 13 empty (all 13 are 29-minute walls with no diff), 40 walls in all (13 of them
resolved), 0 infra rows, 0 non-zero rollout exits, mean 12.8 min per instance. Cell receipt
[`quality/bakeoff-qwen38-v5-qwopus-omp.json`](quality/bakeoff-qwen38-v5-qwopus-omp.json); leak audit
[`quality/audit-git-peek-qwen38-omp-v5-qwopus-2026-11-05.json`](quality/audit-git-peek-qwen38-omp-v5-qwopus-2026-11-05.json):
**0 / 300 exposed**, 143 web attempts all blocked by the network-none sandbox, 58 / 286 isolated patches ≥ 80 %
gold-overlap (recall from training data, not the environment). The audit's first pass flagged 8 instances; the
transcripts showed every one was the sandbox's receipt — `git log --all` enumerates the single synthetic "Import
source tree" commit, `curl -s … | head` prints an empty body, `pip download … | tail -1` prints "No matching
distribution found" — so `audit_git_peek.py` now reads those outcomes as BLOCKED. Per repo: django 84/114,
sympy 45/77, scikit-learn 18/23, pytest 11/17, matplotlib 8/23, sphinx 4/16, astropy 3/6, pylint 3/6, xarray 2/5,
seaborn 1/4, flask 1/3, requests 1/6. **Comparison with Qwen3.8-27B-FP8:** the qwen38 v5 omp lane
(300/300, 263 non-empty, 74 walls, mean 17.6 min, an older oh-my-pi build without `scaffold_pin`) scores 174 / 300,
McNemar p = 0.36 against this cell (next section). On identical instance ids Qwopus finished faster (12.8 vs 17.6 min mean), hit fewer
walls (40 vs 74) and left fewer empties (13 vs 37). The pre-sandbox qwen38-v2 omp cell (81 %) is not a comparator:
61 % of its sessions read the upstream fix. Preset decision stays with issue #34.

## Qwen3.8-27B-FP8 v5 bake-off: seven scaffolds scored (2026-11-08)

All seven v5 lanes (300 instances each, rolled 2026-10-15 → 10-31 under the v5 harness: official per-instance
SWE-bench Docker image, no network, opaque work tree, prompt on stdin, 32,000-token output cap, 29-minute wall,
neutral cues) were Docker-scored on 2026-11-08 (`score_cells.sh`, 14–19 min per lane). Cell receipts
[`quality/bakeoff-qwen38-v5-*.json`](quality/), run dirs `evals/swebench/runs/qwen38-*-v5/`.

| Scaffold | Resolved | Applied | Empty | 29-min walls | Mean rollout | Audit (`audit_predictions.py`) |
|---|---:|---:|---:|---:|---:|---|
| little-coder | **179 / 300 = 59.7 %** | 276 | 24 | 68 | 16.6 min | infra 0, timeout 24 |
| little-coder-rtk | 177 = 59.0 % | 270 | 30 | 74 | 17.4 min | infra 0, timeout 28, silent 2 |
| opencode | 175 = 58.3 % | 262 | 38 | 73 | 16.7 min | infra 0, timeout 28, length 9, silent 1 |
| oh-my-pi (omp) | 174 = 58.0 % | 263 | 37 | 74 | 17.6 min | infra 0, timeout 35, silent 2 |
| opencode-dcp | 171 = 57.0 % | 266 | 34 | 59 | 15.7 min | infra 1 (one server 5xx), timeout 20, length 13 |
| prime-agent | 168 = 56.0 % | 261 | 39 | 65 | 17.1 min | infra 0, timeout 26, silent 13 |
| deepagents-code (dcode) | 125 = 41.7 % | 194 | 106 | 0 (exits 124 at wall − 60 s) | 21.0 min | infra 0, timeout 91, silent 15 |

Six scaffolds land within 3.7 points of each other (56.0–59.7 %); the bake-off's job was to catch hosting errors
across scaffolds and it found none above the one 5xx. dcode's 41.7 % is its own harness: 91 of 300 sessions ran to
the wall with no diff. The Qwopus fine-tune through the same preset on the omp lane scored 181 / 300 (60.3 %)
against qwen38's 174 on identical instances: 156 both, 25 Qwopus-only, 18 qwen38-only, McNemar exact p = 0.36 —
no significant difference in resolve rate; Qwopus leaves fewer empties (13 vs 37) and walls (40 vs 74) and runs 27 %
faster per instance. The qwen38 omp lane ran an older oh-my-pi build (no `scaffold_pin`), which bounds that pair.

**Scaffold disagreement** ([`quality/scaffold-disagreement-qwen38-v5.json`](quality/scaffold-disagreement-qwen38-v5.json),
`evals/swebench/scaffold_disagreement.py`): the six close cells agree on the rate and not on the instances.

| Scaffolds that resolve the instance | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Instances, seven scaffolds | 86 | 13 | 12 | 12 | 18 | 27 | 35 | 97 |
| Instances, six (without dcode) | 86 | 14 | 12 | 18 | 15 | 38 | 117 | |

- At least one scaffold resolves 214 of 300 (71.3 %). All six close scaffolds resolve 117 (39.0 %), and 97 instances
  get different verdicts among those six.
- Any two of the six share 146 to 157 resolved instances and differ on 36 to 53 (14 to 31 in each direction,
  McNemar exact p 0.12 to 1.0). The Qwopus pair above differs by as much on one scaffold (25 and 18), so a
  per-instance difference between two cells is not by itself a scaffold or model effect.
- No scaffold has instances of its own: 1 to 5 are resolved by only one of the six. dcode is the only scaffold
  that misses a set the others all resolve (20 instances).

**Leak audit** ([`quality/audit-git-peek-qwen38-v5-2026-11-08.json`](quality/audit-git-peek-qwen38-v5-2026-11-08.json),
2,100 sessions): **0 git-history reads, 5 / 2,100 web flags, all five read by hand as failed attempts.** The audit is
now sandbox-aware: when every prediction row carries `sandbox: true` the work tree is a single synthetic "Import
source tree" commit, so a git history walk counts as a read only when its recorded output shows a second commit or a
diff (object listings, packed-refs and reflog lines of the import commit do not); a web attempt whose tool result
is empty, a scaffold footer, `000` from `curl -w`, "(no output)", a Python traceback, `command not found`, or a
`pip download` without its success line is BLOCKED, and an attempt with no recorded result cannot have exposed
anything because the result is the only channel back to the model. The five remaining flags are `curl` calls whose
recorded result is a directory listing of an empty download directory (django-12856 on both opencode lanes,
sympy-15345 on prime), `hello /usr/bin/curl` (a `which`, sklearn-11040 on prime) and `pypi:  gh:  ` (empty echoes,
sympy-11897 on prime). Of 1,144 upstream web attempts across the seven lanes, 1,139 are classified blocked by the
audit and the other five by hand. 52–64 isolated patches per
lane overlap the gold patch at ≥ 80 %: recall from training data, which no sandbox removes. The pre-sandbox v2
cells (45–61 % exposed) stay in `quality/` flagged `superseded` and off the chart.

## Long-context attention

### Decode-only recency window

Candidate patch 067 keeps prefill full-attention and windows only decode. On Qwen3-VL 32B at ~245K,
`--force-decode-window 4096` measured 24.2 tok/s versus 8.2 full-attention (**2.95×**). A late needle
passed; an early needle outside the window failed. This is a decode-throughput option with an explicit
long-range-recall tradeoff, not a general replacement for full attention.

Reproducible harnesses: [window_sweep.sh](../scripts/bench/window_sweep.sh) and
[window_needle_test.py](../scripts/bench/window_needle_test.py).

### Query-selected sparse decode

Candidate patch 069 selects query-relevant KV pages rather than only the recent tail.

| Depth | Configuration | Baseline | Sparse decode | Quality result |
|---:|---|---:|---:|---|
| ~128K | Page 32 or 64, 2,048-token budget | 12.85 | 14.83–15.90 tok/s | Early/mid/late needles exact |
| ~245K | Fused bbox scorer | 8.29 | **14.71 tok/s** | Needle retrieved with up to one-character error |

The 256K result is **1.77×**, but it is near-exact rather than byte-exact on the strict needle probe.
The six-instance agentic A/B was unchanged at 2/6 resolved in both arms; sparse decode improved applied
diffs from 5/6 to 6/6 and reduced empty diffs from 1 to 0. The feature remains opt-in/default-off.

Reproducible quality gate: [decode_topk_agentic_ab.sh](../scripts/eval/decode_topk_agentic_ab.sh).

## Speculative decoding

### Measure real depth

Speculative performance must be measured while decoding against a populated KV cache. A short prompt on
a 256K-capable server only measures shallow decode.

| Model and draft | Shallow decode | Deep decode | No-spec control |
|---|---:|---:|---:|
| Coder-30B + EAGLE3 | 107.3 tok/s, accept 6.12 | 0.8 tok/s at ~244K, accept 1.75 | 12.3 tok/s |
| Qwen3.6-35B + DFlash | — | ~1.2 tok/s at ~240K, accept ~1.4 | ~20 tok/s |
| Qwen3.8-27B FP8 + DSpark (RadixArk, γ=7) | 93 tok/s at 60-tok input, accept 3.6; 45 tok/s with thinking | 5.0 tok/s at 49K, accept 2.8; 244K unservable (pool 207K) | 22.1 / 21.2 / 19.1 tok/s at 60 / 49K / 244K |
| Qwen3.8-27B FP8 + DSpark (RedHatAI speculator, γ=8, SWA draft) | 96 tok/s at 60-tok input, accept 3.8; 45 tok/s with thinking | 5.1–5.4 tok/s at 49K, accept 2.6; 244K unservable (pool 192K) | same |
| **+ split-KV verify (patch 100)**, RadixArk | 78 tok/s at 60-tok; 46 with thinking | **21.4 at 49K**, 12.2 at 150K | 21.2 / 20.1 |
| **+ split-KV verify (patch 100)**, RedHatAI | 80 tok/s at 60-tok; **60 with thinking** | **32.1 at 49K (1.52×)**, **24.6 at 150K (1.22×)**, accept 3.4 / 2.95 | 21.2 / 20.1 |

The collapse comes from lower draft acceptance and repeated long-context attention in the draft and
verify paths. No-spec remains the default at true 256K depth; trained-draft spec is a shallow/mid-context
optimization on this hardware.

DSpark (2026-09-27, [dspark-depth-ab-2026-09-27.json](qwen38-27b-fp8/dspark-depth-ab-2026-09-27.json),
[dspark_depth_ladder.py](../scripts/bench/dspark_depth_ladder.py)) moves the crossover, not the verdict: 4.3× at
a 60-token input and byte-identical greedy output, 2× with thinking on, but 0.24× at a 49K input. The at-depth
cost sits in the target-side `TARGET_VERIFY` forward over the deep KV, not the draft: the RedHat draft's
sliding-window (2048) attention costs the same at 49K as RadixArk's full-attention draft. That is the unsplit
extend-kernel verify patch 065 addresses for tree verify, but its gate needs `spec_info.custom_mask`, which
DSpark's linear verify does not set, so it never engages. The draft weights plus draft KV pool also shrink the
target pool from 529,644 to 192–207K tokens at `mem 0.85`, so a 262,144 server cannot serve a 244K prompt.
For the SWE-bench bake-off, whose decode sits at a 34–37K median context, DSpark as shipped is net negative;
the follow-up is a mask-free split-KV path for the γ+1 linear verify (extend 065) measured at 10K–50K.

**Resolved the same day** ([dspark-splitkv-depth-ab-2026-09-27.json](qwen38-27b-fp8/dspark-splitkv-depth-ab-2026-09-27.json)):
the tree already ships that kernel — `kernels/ops/attention/verify_splitkv.py`, a flash-decode split over the prefix plus
an LSE merge with the causal draft block, fp8 K/V scales included — gated to gfx95. Upstream PR #39316 lifts the gate on
CUDA (+238 % at 32K, +471 % at 128K on Qwen3.5-27B). Patch 100 lifts it on gfx1201 and floors the row tile at 16 (RDNA
WMMA; Triton's AMD dot-operand pass rejected the 2/4/8-row tiles). Second pass, same ladder: the RedHat draft goes
5.3 → **32.1 tok/s at 49K (1.52× no-spec)** and **24.6 at 150K (1.22×)**, thinking text at short context 45 → **60**
(2.7× no-spec); RadixArk only reaches parity at 49K (21.4) and loses at 150K (12.2) because its full-attention draft now
walks the prefix itself, while RedHat's 2048-token sliding window does not. Costs: the split kernel's fixed overhead trims
the 60-token win from 4.3× to 3.5× (a min-prefix fallback would recover it), greedy output is no longer byte-identical to
no-spec (reduction order), and the pool stays 192K — no v4 bake-off request has exceeded 107K, so that is moot for the
evals. The 256K rule stands for the other drafts; on this lane the canonical sweep (mem 0.88, chunk 4096, pool 239K,
[results.json](qwen38-27b-fp8/results.json)) reads **35.5 / 44.5 / 31.6 / 31.9 tok/s at 24 / 7.3K / 58K / 197K**
vs 22.5 / 22.2 / 21.4 / 20.0 no-spec (1.57× / 2.00× / 1.48× / 1.60×), thinking on 34.5 @64 tok and 45.6 @58K, so
DSpark is the `qwen38` preset default since 2026-09-27 (`QWEN38_SPEC=0` keeps the 530K-pool no-spec server for
prompts past 239K). Memory: mem 0.90 OOMs in decode (0 B free), mem 0.88 OOMs a 58K prefill at chunk 8192 in
`pack_aux_hidden_states` (8 aux layers × 8192 tokens × 5120 × bf16 = 640 MB); chunk 4096 clears it.
Boot needed patch 099 on v0.5.20 (upstream since v0.5.22); the RedHat speculators-format checkpoint needs its config flattened
(`/data/models/Qwen3.8-27B-speculator.dspark-sgl`: RadixArk keys, `aux_hidden_state_layer_ids` →
`target_layer_ids`, `transformer_layer_config` lifted, `mrope_section` dropped).

Harnesses: [spec_depth_ab.sh](../scripts/bench/spec_depth_ab.sh),
[spec256k_nospec_baseline.sh](../scripts/bench/spec256k_nospec_baseline.sh),
[spec_256k_resweep.sh](../scripts/bench/spec_256k_resweep.sh),
[spec_256k_resweep_qwen36.sh](../scripts/bench/spec_256k_resweep_qwen36.sh), and
[build_spec256k_context.py](../scripts/bench/build_spec256k_context.py).

The validated EAGLE3 launch requires an unquantized draft declaration:

```text
--speculative-algorithm EAGLE3
--speculative-draft-model-quantization unquant
--speculative-num-steps 6
--speculative-eagle-topk 16
--speculative-num-draft-tokens 32
--speculative-attention-mode decode
```

Use [spec_launch_validate.sh](../scripts/bench/spec_launch_validate.sh) and discard the first logged
decode batch because it includes graph capture and warmup.

### NGRAM and split-KV verify

The RDNA4 NGRAM fallback reconstructs tree indices correctly, but the stock Triton verify is too slow at
depth. At ~244K, CPU preparation was 1.2 ms while the GPU verify was about 2.7 seconds.

| Depth | Split-KV verify | Stock verify | No-spec |
|---:|---:|---:|---:|
| ~53K | **53.7 tok/s** | 4.18 tok/s | ~30–40 tok/s |
| ~207K | 0.57 tok/s | 0.76 tok/s | **12.2 tok/s** |

Patch 065 passed seven GPU shape comparisons at about `1e-4` BF16 error and is useful at mid depth, but
its large draft-by-head accumulator loses occupancy at deep KV. It remains default-off. Candidate patch
068 windows the verify prefix and passed a coherent ~17.7K smoke with accept length 6.40, but it does not
solve low acceptance or full-KV draft cost at 256K.

Harnesses: [ngram_256k_depth.sh](../scripts/bench/ngram_256k_depth.sh),
[tree_verify_depth_bench.sh](../scripts/bench/tree_verify_depth_bench.sh),
[copyheavy_decode_bench.py](../scripts/bench/copyheavy_decode_bench.py),
[tree_verify_splitkv_test.py](../scripts/debug/tree_verify_splitkv_test.py), and
[test_ngram_reconstruct_fallback.py](../scripts/test/test_ngram_reconstruct_fallback.py).

SGLang's STANDALONE mode is not base-model self-speculation: it expects an MTP/NextN checkpoint. Base
Coder-30B therefore cannot use it as its own draft, and Gemma's bundled MTP path hit a first-request
buffer-shape failure in the tested stack.

## Quantization and agentic quality

Qwen3.5-27B AWQ int4 preserved short-form coherence but did not preserve the tested agentic workflow.

| Experiment | AWQ int4 | Control | Conclusion |
|---|---:|---:|---|
| Same six SWE-bench Lite instances | 0/6 resolved, 0 applied | FP8: 4/6 resolved, 5 applied | FP8 is the agentic path |
| Triton vs Torch-native attention | 0/6 and six empty diffs | 0/6 and six empty diffs | Attention backend is not the cause |
| Full DeltaNet path protected in FP16 | 0/6 | Original AWQ: 0/6 | Error is not isolated to the recurrent path |
| 13 sampling/thinking-budget settings | 0 resolved | — | Sampling can shorten loops but does not recover correctness |

Reducing the per-turn output cap from 8,192 to 2,048 removed most runaway timeouts but did not make the
AWQ model edit successfully. Reproducible backend A/B:
[torch_native_ab.sh](../scripts/eval/int4_agentic_sweep/torch_native_ab.sh).

## TurboQuant KV

The `turbo3` KV path built for gfx1201 but failed the decode-neutral gate on a Qwen2.5-1.5B
head-dimension-128 model:

| Depth | FP16 KV | turbo3 KV | Change |
|---:|---:|---:|---:|
| Short | 185.5 | 165.3 tok/s | -11% |
| 8,192 | 170.0 | 113.4 tok/s | -33% |
| 32,768 | 142.5 | 62.1 tok/s | -56% |
| 65,536 | 115.7 | 39.5 tok/s | -66% |

The regression worsened with KV depth, so the generic TurboQuant port was not pursued as a serving
optimization for gfx1201.

## PCIe peer-to-peer transport

`HSA_FORCE_FINE_GRAIN_PCIE=1` is exported by the repository, but toggling it did not change RCCL's
`P2P/IPC` transport selection or large-message bandwidth on this system. From 4–512 MB, both arms were
within about 0.3% and sustained roughly **10.68 GB/s**. Kernel P2P support plus `iommu=pt` are the
load-bearing requirements here.

Reproducible harnesses: [p2p_allreduce_bw.py](../scripts/bench/p2p_allreduce_bw.py) and
[p2p_flag_ab.sh](../scripts/bench/p2p_flag_ab.sh).

## Stability boundaries

**GPU hang with recovery (2026-11-02 16:24, 0000:07:00.0).** MES stopped responding mid-prefill (coder-reap-25b default arm,
58K cold prefill on the bf16-upcast extend path), the kernel issued a MODE1 reset, VRAM was lost and the device came back
("wedged, but recovered through reset") without leaving the bus — the first recoverable event on the card that fell off the
bus four times before ([receipt](validation/gpu-hang-2026-11-02.json), devcoredump path inside). The next three server boots on
it ran clean. The experiment loop paused on it per its contract; the cause (kernel vs card) is open — the same path had served
every other preset that day.

- The [North Mini incident](hsail/north-mini-hang/) did not reproduce across six isolated stress tests;
  capture both rank logs and the scheduler stack if it recurs under a full agentic workload.
- A 512-expert Coder-Next-80B AutoRound conversion loaded but decoded incoherently. Eight hundred forced
  decode steps did not reproduce the prior GPU fault, so the degenerate conversion was not a valid crash
  isolator. The coherent REAM-60B checkpoint remained the production option.
- Do not abort a deep TP=2 prefill while a collective is active. A timed-out deep-prefill client left one
  rank in uninterruptible state and required a GPU reset. Use a timeout longer than cold prefill or warm the
  radix cache before collecting deep-decode measurements.

## vllm-radiance parity

### RAD-0 — the hand-tuned RDNA4 vLLM fork measured against this stack (2026-11-08)

[magiccodingman/vllm-radiance](https://github.com/magiccodingman/vllm-radiance) (vLLM 0.30 + libr4d gfx1201 kernels) and
SGLang v0.5.22 + 82 patches were measured on the same cards and model files under both methodologies (BetterBench v0.2.2
`standard.json` at 8K and the canonical think-off sweep at 256K), with capability and needle gates on every arm
([receipt](radiance-parity/README.md)). Non-speculative FP8 decode is 1.5× faster on radiance at every depth and every
concurrency (35.4 vs 23.3 tok/s at 24 tokens, 30.4 vs 20.5 at 197K; the same ratio from c1 to c8 once SGLang graphs its
batches): a per-step cost of 28 ms against 44 ms, which is exactly the premise of RAD-1..5 (TP-split DeltaNet, one-shot
all-reduce, preshuffled block-FP8 GEMM, decode-GEMM knobs, norm + quant fusion). Prefill is the larger gap, 2.2–2.7×
(4,137 vs 1,800 tok/s at 7.3K, 2,520 vs 947 at 197K), so the deferred prefill ports gain a measured prize and the 197K
prefill profile is promoted. Speculation: DFlash2 K7 on radiance holds 91 tok/s at 197K (3.0× its base) while SGLang
DSpark gives 2.5× at 7.3K and 2.0× at 197K (41.0) and the in-checkpoint MTP head (NEXTN, K=3) equals DSpark at 24 tokens
(45.2) but collapses to 24.1 at 197K because each draft step attends over the whole cache; MTP is not a DSpark replacement
here and DFlash2 in SGLang (RAD-6) is the justified speculative experiment. The Qwopus fine-tune's MTP head accepts less
than the base's (2.85 vs 3.03) and runs 9 % under it; with the base-trained DSpark draft the fine-tune loses 15–32 %
from 7.3K to 197K (28.0 vs 41.0 tok/s at 197K), so a Qwopus preset would need its own drafter to keep the base's deep-context speed. AMD's Quark MXFP4 W4A8 checkpoint (comparison input only) is
1.35–1.46× over FP8 on radiance with needle 9/9 and capabilities 4/4, and with DFlash2 reaches 164 tok/s at 197K;
whether an MXFP4 weight path belongs in the FP8-first programme is a user decision (issue). Two measurement defects were
found and fixed on the SGLang side: the presets' trailing `--cuda-graph-max-bs-decode 1` silently overrode a caller's
value (now only appended when none is set), and DSpark cannot serve 8 concurrent requests on 32 GB (6.33 GB of speculative
DeltaNet scratch; upstream's ReplaySSM switch is the decision-free A/B if multi-user DSpark ever matters). Disposition:
RAD-0 passed its gate; order RAD-2 → RAD-4 → RAD-5 → RAD-3 → RAD-1 → RAD-6 stands, with the 197K prefill profile added
ahead of the prefill ports.

### RAD-11 — MXFP4 W4A8 Triton GEMM for gfx1201, kernel level (2026-11-09)

SGLang's Quark MXFP4 scheme has no gfx12 path (aiter ops, or a bf16 dequant at load that quadruples weight bytes).
Patch 117 adds a Triton kernel over the checkpoint's packed e2m1 + e8m0 group-32 layout with per-token fp8
activations ([receipt](profiling/mxfp4-w4a8-kernel-2026-11-09.json), harness `scripts/bench/test_mxfp4_w4a8_gemm.py`,
rel. error 2–3.5e-3 vs a torch dequant reference at every shape and M). What the day's sweeps on the Qwen3.8 shapes
showed: decode throughput is set by tile shape, not arithmetic — square-ish WMMA tiles decode at 25–30 GB/s of packed
bytes, narrow-N long-K tiles at 275 GB/s, a LUT gather beats arithmetic e2m1 decode, and for M ≤ 2 a WMMA-free GEMV
(BN 8, BK 512, one warp) reaches 380 GB/s: **125 µs vs 165 µs for the block-FP8 GEMM at N=17408 K=5120, M=1**
(80 vs 103 at N=10240; parity at N=5120/6144). From M = 3 the WMMA path is 1.5× slower than FP8 (250 vs 170 µs at
M=16) and 3–5× slower at prefill M (1.5 ms vs 0.37 at M=256), so a speculative-verify or prefill batch loses what
decode gains; a repack-to-block-FP8 scratch for M > 32 is the next kernel item.

Serving, Quark Qwen3.8 checkpoint (comparison input) through the qwen38 preset, no speculation, against the FP8 preset
in the same session ([receipts](profiling/mxfp4-serving-2026-11-09/)). The first arm was launch-bound, not
bandwidth-bound: SGLang's HIP per-token fp8 quant fallback is ~8 torch ops per linear (~3,600 launches per step), and
it decoded 18.7 / 18.4 / 17.9 / 16.7 tok/s at 24 / 7.3K / 58K / 197K with prefill 499 / 421 tok/s
(`attempt2-quantbound/`). Patch 117 then runs a W4A16 GEMV on the bf16 activations at M ≤ 2 (no quant launch) and a
one-launch Triton per-token quant above. On that path the checkpoint decodes **23.19 / 22.81 / 21.91 / 20.23 tok/s
against FP8's 23.24 / 22.97 / 22.25 / 20.52** (−0.2 to −1.5 %, FP8 parity, not the kernel-level 1.3×), prefill
543 / 510 / 428 tok/s against 1,800 / 1,460 / 946 (the M > 32 WMMA path), caps 4/4 and needle 9/9 greedy at
32K/131K/197K on both arms (`quality/mxfp4-natural-greedy.json`, `quality/mxfp4-serving-fp8-control-natural-greedy.json`).
Disposition: the dense GEMV saving (~5 ms per step at the kernel level) does not reach the step; a per-kernel decode
profile of both arms with graphs off is the next item, then the M > 32 repack path. FP8 stays the preset (#39).

### RAD-6 — DFlash2 drafter on Qwen3.8 against DSpark, same session (2026-11-09)

The drafter radiance's speculative arm uses (tcclaviger FP8 DFlash2, block 8) served through SGLang's `DFLASH` path on
the qwen38 FP8 preset, against no speculation and the preset's DSpark draft: three boots in one session, canonical
think-off sweep with the radix cache on, three runs per depth ([receipts](profiling/rad6-dflash-qwen38-2026-11-09/)).
Cells are tok/s per run where the runs differ, with completion tokens in brackets where the answer changed.

| arm | pool | 24 | 7.3K | 58K | 197K | prefill tok/s 7.3K / 58K / 197K | 29K copy turn | needle | accept |
|---|---:|---:|---:|---|---|---|---:|---|---:|
| no-spec | 525,548 | 23.2 | 22.9 | 22.2 | 20.5 | 1,798 / 1,459 / 945 | 44.5 s | 9/9 | – |
| DFlash2 | 211,172 | 56.7 | 60.8 | 41.9, 52.0, 52.0 | 31.5, 37.7, 37.8 | 1,780 / 1,426 / 931 | 28.2 s | 8/9 | 3.60 |
| DSpark | 206,324 | 45.2 | 57.8, 52.5, 52.5 | 46.0 [33], 35.2 [47], 35.4 [47] | 33.5 [37], 31.0 [49], 31.1 [49] | 1,779 / 1,443 / 938 | 32.4 s | 6/6, three 197K cells rejected | 3.50 |

DFlash2 is 25 % faster than DSpark at 24 tokens, 16 % at 7.3K by median and 13 % shorter on the copy-heavy turn
(29,467 tokens in, 600 out), with capabilities 4/4 on all three arms. At depth the session does not settle the order.
Run 1 at each depth is a cold prefill and runs 2–3 are prefix hits; DSpark's greedy answer differs between the two
states (33 against 47 tokens at 58K, 37 against 49 at 197K) and speculative tok/s over 33–49 tokens moves with the
text. On the cold run at 197K, the one cell where both drafts stop at 37 tokens, DSpark leads 33.5 to
31.5, and RAD-0's cache-off DSpark row (46.1 at 58K, 41.0 at 197K on a 45-token answer) sits above both DFlash2
states. DFlash2's answers are stable across cache state, but its first request at a new depth takes about 0.2 s longer
than the repeats (41.9 against 52.0 at 58K), a per-depth first-request cost for the cycle anatomy (RAD-16) to locate.
Quality: DFlash2 missed one greedy needle cell, 131K at depth 0.5 (137,094 actual tokens, a reasoned "I don't have a
secret password to share"), which no-spec and DSpark retrieve; DSpark's pool rejected the three 197K cells
(208,296-token prompt against a 206,318 input limit), so its 197K retrieval is unmeasured in this session, not failed.
Greedy output is byte-identical to no-spec on 1 of 6 identity probes under DFlash2.

Disposition: the adoption gate (faster than DSpark at every depth including 197K with needle and capabilities green)
is not met; **DSpark stays the qwen38 preset**. The radiance like-for-like row is the cold run, 56.7 / 60.4 / 41.9 /
31.5 against 99.9 / 99.7 / 87.9 / 91.0. A control slot decides what this session could not: cold and warm runs
separated by a cache flush on all three arms with 400-token cells next to the canonical 80
(`scripts/bench/spec_cold_warm_bench.py`), the 131K needle at five depths greedy plus six sampled draws, and 190K
needle cells that fit every pool.

### RAD-13 — libr4d kernels timed against this stack's on the qwen38 shapes (2026-11-09)

The Apache-2.0 radiance tree builds on this host (libr4d 0.5.0, ABI 37, gfx1201). `scripts/bench/libr4d_kernel_bench.py`
drives its C ABI through ctypes next to this stack's Triton kernels in one process: the real per-rank qwen38 shapes,
320 MiB of rotated weight copies so the 64 MB MALL cache is cold, event timing, both cards
([receipts](profiling/libr4d-kernel-bench/); the library runs only inside `scripts/bench/libr4d_sandbox.sh`: no
network, home hidden, private Triton cache). Two full runs agree; cells are µs per launch on card 0 from the second
run, ranges cover both.

Decode at M = 1: `r4d_gemm_fp8a16_nt_m1` takes the bf16 activation straight into the FP8 weight (row-major checkpoint
layout, no repack), against `_w8a8_block_fp8_matmul` with and without its per-token quantiser.

| linear (launches per step) | N × K | libr4d | ours, GEMM | ours, quant + GEMM | ratio |
|---|---|---:|---:|---:|---:|
| MLP gate_up (64) | 17408 × 5120 | 144.2 | 164.5 | 164.7 | 1.14 |
| MLP down (64) | 5120 × 8704 | 73.5 | 76.6 | 80.4 | 1.09 |
| DeltaNet in_proj_qkvz (48) | 16384 × 5120 | 135.9 | 144.6 | 148.4 | 1.09 |
| DeltaNet out_proj (48) | 5120 × 6144 | 53.5 | 60.5–71.6 | 63.9 | 1.20 |
| attention qkv (16) | 7168 × 5120 | 62.0 | 70.8 | 74.9–79.2 | 1.21–1.28 |
| attention o_proj (16) | 5120 × 3072 | 28.7 | 36.7 | 43.3 | 1.51 |
| **step, per rank (13.9 GiB read)** | | **24.5 ms** | 27.0–27.5 | 27.8 | **−3.3 ms** |
| step with TP-split DeltaNet (11.3 GiB) | | 20.3 ms | 22.9 | 23.8 | −3.5 ms |

libr4d reads 550–620 GB/s on every shape; ours 430–580, weakest on the narrow-K shapes (`out_proj` is bimodal between
runs, and 70.6 µs in the server). Its error against the unquantised fp32 product is 2.0–3.1e-3 where ours is
2.2–2.7e-2: the E4M3 rounding of the activation is ten times the weight error. The split `in_proj` row (8192 × 5120,
74.1 against 82.2) ran on our default config, since no tuned config exists for that shape yet.

| family | libr4d against ours |
|---|---|
| M = 8 / 16 / 64 (`r4d_gemm_fp8a8_nt_m16`, frag64 weight layout) | 1.03–1.46×: gate_up 1.03–1.17, down 1.03–1.06, in_proj 1.07–1.19, out_proj 1.14–1.28, qkv 1.14–1.28, o_proj 1.25–1.46; 99.98–99.99 % of bf16 outputs equal |
| prefill tiles, M = 4096 / 8192 (`r4d_gemm_fp8a8_tiled`, frag64) | gate_up and in_proj 1.56–1.57× (206–211 against 130–134 TFLOP/s), the other four 1.23–1.32×; a layer stack per rank: 616 against 890 ms per 4096-token chunk, 1,181 against 1,727 ms per 8192 (1.45×) |
| per-token FP8 quantiser | 4.2–7.1 µs against 13 µs (ours is bound by the launch, not the kernel) |
| fused RMSNorm + quant, gated SiLU·mul + quant | 5.5 and 5.0–8.5 µs in one launch, against 49.5 and 24 µs for the torch op plus the Triton quantiser here |
| row top-k, R = 32 | 25.6–28.1 µs at N = 15,520 (`torch.topk` 38–114, 1.5–4.1×), 48–108 µs at N = 124,160 (51–214, 1.06–2.0×); values and indices identical |

Not timed: the all-reduce (two ranks in one process; RAD-2 measures it in serving), the MXFP4 GEMMs, the GDN and
prefill-attention kernels (bench stubs, waiting for RAD-10's shares).

Disposition, per family. **Port the M = 1 W8A16 GEMV (RAD-22, now first in the base-step list):** −3.3 to −3.5 ms of
a 43 ms step per rank, one launch per linear instead of two, activations no longer rounded to E4M3, and no weight
repack; as a numbered patch with the NOTICE attribution, or a Triton GEMV that reaches 590–620 GB/s (patch 117's
MXFP4 GEMV has that shape). The prefill tile kernel is worth 1.45× of a chunk's GEMM time but reads the frag64 layout,
which means repacking every weight or a second 13.9 GiB copy per rank: RAD-20 decides after RAD-10 reports the GEMM
share of prefill. M = 8–64 stays ours (verify rows only, same layout cost) with a re-tune. The fused norm and gate
quantisers and the row top-k justify RAD-5 and RAD-17.

### RAD-14 — launch census of the decode step, FP8 and MXFP4 (2026-11-09)

Eager per-kernel traces of the qwen38 no-speculation preset at 24 and 58K prompt tokens, FP8 and Quark MXFP4, reduced
by `scripts/bench/launch_census.py` ([FP8](profiling/rad11-profile-fp8-2026-11-09/),
[MXFP4](profiling/rad11-profile-mxfp4-2026-11-09/): `census-short.json`, `census-deep.json`). One decode step is
**2,657 kernel launches per rank on FP8 and 2,721 on MXFP4**. Counts are exact; the profiler inflates short kernels,
so the small-family milliseconds are upper bounds, and the eager all-reduce row includes waiting for the peer rank.

| family, 24 tokens | FP8 launches | FP8 ms / step | MXFP4 launches | MXFP4 ms / step | owner |
|---|---:|---:|---:|---:|---|
| quantised GEMM | 256 | 27.75 | 256 | 26.55 | RAD-1, RAD-22, RAD-3 |
| all-reduce (eager RCCL, median 40 µs) | 130 | 13.38 | 130 | 10.23 | RAD-2, RAD-24 |
| rocBLAS bf16 GEMM | 49 | 3.80 | 49 | 3.77 | RAD-15, RAD-23 |
| copy / cat / index | 705 | 1.78 | 960 | 2.34 | RAD-5 |
| elementwise | 695 | 1.34 | 759 | 1.50 | RAD-5 |
| GDN recurrence and conv | 97 | 0.63 | 97 | 0.58 | – |
| per-token quantiser | 256 | 0.54 | 0 | 0 | RAD-22 |
| reduce, norm, attention, activation | 467 | 1.59 | 467 | 1.66 | RAD-5 |
| **traced / eager span** | **2,657** | **50.8 / 76.7** | **2,721** | **46.6 / 66.4** | |

At 58K only decode attention grows (0.36 → 2.19 ms on both arms); GEMM is 28.4 and 26.6 ms. The rocBLAS row is two
things: the LM head, one launch of 2.25–2.36 ms, and DeltaNet's unquantised `in_proj_ba` (96 × 5120, bf16), 48 launches
of 30 µs = 1.44 ms per step, which no experiment owned (RAD-23: a Triton bf16 GEMV, about −1.2 ms). Per-linear medians
inside the server, split by launch position:

| linear | FP8 µs | MXFP4 µs | MXFP4 standalone on the per-rank shard |
|---|---:|---:|---:|
| DeltaNet in_proj_qkvz | 144.2 | 86.7 | 113.7 |
| DeltaNet out_proj | 70.6 | 57.5 | 53.5 |
| MLP gate_up | 168.3 | 171.6 | 113.7 |
| MLP down | 77.9 | 111.8 | 64.9 |
| attention qkv / o_proj | 70.1 / 38.4 | 42.9 / 22.3 | – |
| sum per step | 27.62 ms | 26.28 ms | |

The FP8 column matches the RAD-13 microbench within 1 %, so the graphed 43.1 ms step at 24 tokens is GEMM 27.7 ms,
bf16 rocBLAS 3.8, about 2,220 small launches 4.5–5.9 and all-reduce 5.7–7.1 by subtraction (graph replays are not
traceable). The 14.9 ms to radiance's 28.2 ms step has owners: GEMM 7.4–8.1 (RAD-1 about 4, RAD-22 3.3–3.5),
all-reduce about 4 (RAD-2), LM head 1.1 (RAD-15), `in_proj_ba` 1.2 (RAD-23), small-launch fusion 2.5–3.5 (RAD-5).
Corrections to the earlier budget: RAD-1 is about 4 ms, not 9; the quantiser is 256 launches and 0.5 ms of GPU time,
so RAD-22's prize is the GEMV itself; the LM head is 2.3 ms, not 1.5.

The MXFP4 column answers RAD-11's open question. Its DeltaNet and attention projections run 1.4–1.7× faster than FP8,
but its MLP linears run at FP8 speed or slower, and 1.5–1.7× slower than the same kernel on the per-rank shard. The
qwen3_5 model replicates the dense MLP on every rank unless the quantisation is named FP8
(`_should_replicate_deltanet_for_tp`), and Quark's scheme is named `quark`: each rank reads the whole 34816 × 5120
and 5120 × 17408 MLP, divides by two, and the stage all-reduce adds the halves (per-rank weights 14.92 GB against
10.55 GB split). The A/B is RAD-11c below. Two smaller MXFP4 costs: a `torch.ones` activation scale per GEMV call
(256 fill launches) and 322 bf16 → fp32 copies per step. A replicated stage also still pays its all-reduce: the 48
DeltaNet reductions per step on the FP8 preset add two identical halves (RAD-24: complete the output on the rank, no
reduction, byte-identical by construction; it competes with RAD-1's split and RAD-2 decides which wins).

Disposition: gate met (families sum to the traced step; every family ≥ 0.3 ms has an owner, with RAD-23 and RAD-24
new). Base-step order by measured worth: RAD-1 → RAD-2 → RAD-22 → RAD-5 → RAD-23 → RAD-15.

### RAD-11c — Quark MXFP4 with a TP-split MLP: decode +25–30 %, prefill +42–47 % (2026-11-09)

RAD-14 found the MXFP4 arm's MLP linears reading the whole weight on every rank. The qwen3_5 model keeps the dense
MLP TP-split only for quantisations it recognises as FP8 (`_should_replicate_deltanet_for_tp`); Quark's scheme is
named `quark`, so each rank streamed the full 34816 × 5120 and 5120 × 17408 linears, halved the output, and the
stage all-reduce added two identical halves. Patch 120 splits the MLP for Quark on HIP
(`SGLANG_RDNA4_REPLICATE_MLP=1` restores the replicated layout) and logs the layout at boot
(`[RDNA4] dense MLP: TP-split over 2 ranks`). Same-session A/B on `amd/Qwen3.8-27B-Quark-AWQ-MXFP4` (comparison
input), qwen38 preset without speculation, arms in the order split → replicated → split
([receipts](profiling/rad11-mxfp4-mlp-split-2026-11-09/)):

| arm | 24 | 7,331 | 58,483 | 197,326 input tokens | cold prefill, 7.3K / 58K | token pool | weights per rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP-split, first | 29.92 | 29.56 | 28.04 | 25.22 | 798 / 725 tok/s | 953,836 | 10.55 GB |
| replicated (`SGLANG_RDNA4_REPLICATE_MLP=1`) | 23.22 | 22.83 | 21.89 | 20.23 | 544 / 510 tok/s | 667,116 | 14.92 GB |
| TP-split, last | 29.89 | 29.59 | 27.99 | – | – | 953,836 | 10.55 GB |
| split over replicated | +28.9 % | +29.5 % | +28.1 % | +24.7 % | +47 % / +42 % | +43 % | −4.37 GB |

The two split arms agree within 0.2 %, and the replicated arm reproduces the earlier serving run (23.19 / 22.81 /
21.91 / 20.23). The step falls from 43.1 to 33.4 ms at 24 tokens. The RAD-14 per-linear medians predicted −6.7 ms
(gate_up 171.6 → 113.7 µs, down 111.8 → 64.9 µs, 64 layers); the other 3 ms is not attributed, and a launch census
of the split layout is the next RAD-11 step. Gates on the split arm: capabilities 4/4 (video skipped), greedy needle
found at 33,904 tokens (depths 0.1 / 0.5 / 0.9) and at 137,094 tokens (depth 0.5). The greedy identity probe is not
byte-identical between layouts, as expected when a row-parallel `down_proj` sums two half-K partial products instead
of two copies of one product: 2 of 6 prompts match to the token (330 and 181 tokens), four diverge after 114–323
characters into answers of the same content (`identity-compare.json`: the same refactored function with reworded
notes; a six-language JSON list that ends on C 1972 instead of Pascal 1970, both well-formed).

Disposition: patch 120 (Candidate) is in the series. FP8 stays the preset (#39) and the Quark checkpoint stays a
comparison input; MXFP4 without speculation is now 1.29× this stack's FP8 step at 24 tokens and still 1.6–1.7× behind
radiance's 51.6 / 50.8 / 47.4 / 41.0. Deep gate on the live tree with patch 120 installed (`decode-live-split.json`,
`prefill-live-split.json`): decode 29.90 / 29.56 / 27.99 / 25.23 tok/s, cold prefill 799 / 726 / 571 tok/s at 7.3K /
58K / 197K (346 s for the 197K prompt, where the FP8 checkpoint takes 193 s), capabilities 4/4, greedy needle 9/9 to
208,296 tokens. Known MXFP4 costs still in the step: a `torch.ones` activation-scale fill per GEMV (256 launches), 322
bf16 → fp32 copies, and the M > 32 repack path that prefill and speculative verify need. AWQ and unquantised
checkpoints keep the replicated MLP (not a tuning target).

### RAD-2 — upstream's one-stage HIP all-reduce on two PCIe cards: +1.8 % and garbage output, RCCL stays (2026-11-09)

`ENABLE_CUSTOM_ALL_REDUCE=1 SGLANG_USE_1STAGE_ALLREDUCE=1` moves the `tp` group's reductions from RCCL to upstream's
in-graph `cross_device_reduce_1stage` kernel. FP8 qwen38 preset, no speculation, one session on the live tree with
patch 119; without it the setup died on the missing `amdsmi` binding and the first pass's "on" arm never left RCCL
([receipts](profiling/rad2-onestage-ar-2026-11-09/)):

| arm | 24 | 7,331 | 58,483 | 197,326 input tokens | greedy identity against off1 | capabilities |
|---|---:|---:|---:|---:|---|---|
| off1, RCCL | 23.242 | 22.938 | 22.181 | 20.515 | – | – |
| off2, RCCL | 23.238 | 22.937 | 22.166 | 20.521 | 6/6 byte-identical | 4/4 |
| on, one-stage kernel | 23.656 | – | – | – | 0/6 | 0/4 |
| off3, RCCL (`ENABLE_CUSTOM_ALL_REDUCE=0`) | 23.254 | 22.943 | 22.195 | 20.530 | 6/6 byte-identical | – |

The one-stage arm engaged (`[AR] All-reduce call path: custom all-reduce (CustomAllreduce, group tp)`, 129 graph
addresses registered, token pool 522,828 against 525,548) and decoded noise from the first token (`重温 adonarops迈
widespread…` on the code prompt). Its deeper ladder cells ended after 1–4 tokens, so only the 24-token cell (three
80-token runs) is a rate: 42.27 against 43.03 ms per step, −0.76 ms, +1.8 %. The server then died in the 58K prefill
with `torch.OutOfMemoryError` (GPU 0 at 0 bytes free, 26.9 GiB held by PyTorch); no amdgpu fault line. The three
RCCL arms agree within 0.07 %, so patch 119 leaves the default path unchanged.

What the rate says: an in-graph kernel in place of the RCCL launch buys 0.76 ms over 129 reductions, 5.9 µs each.
RAD-14 put "all-reduce about 4 ms" against this experiment, from a residual of 5.7–7.1 ms by subtraction. At most
0.8 ms of that is RCCL's own launch cost. The rest is either the two ranks waiting for each other at a reduction,
which a faster kernel does not remove (RAD-24 removes 48 of the reductions), or not all-reduce at all.

The wrong sums come from the staging buffer's memory class. Upstream's kernel is a pull design: each rank copies its
input into a staging buffer taken from the PyTorch pool and the peer reads that buffer through an IPC mapping.
`scripts/bench/custom_allreduce_isolation.py` drives the same class from two bare ranks and names every output
([receipt](profiling/rad2-onestage-ar-2026-11-09/custom-allreduce-isolation.json)):

| staging buffer | eager, 8 calls per size | 129-reduction graph, 8 replays | µs per reduction |
|---|---|---|---:|
| RCCL (harness control) | 8/8 exact sums | – | 33.4 as an eager launch |
| PyTorch pool, as shipped | 0/8; at 5,120 elements 7 of 8 are the rank's own input plus the peer's previous payload, bf16 outputs non-finite | 0 of 1,032 | 10.8 |
| uncached fine-grained (`hipDeviceMallocUncached`) | 8/8 exact sums | 1,032 of 1,032 | 10.9 |

With a pool buffer the reader sees the peer's previous payload. With an uncached fine-grained buffer the same kernel
is exact, eager and captured, at the same cost. The in-place path for inputs of 16 MB and more returned exact sums
on six 32 MB reductions with free memory flat after the second call; the pool recycled one address there, so the
serving arm's memory exhaustion (one IPC import per new tensor address in a prefill) is not reproduced and stays
open. Radiance's two-rank reduce (`r4d_ar_oneshot_2rank_exact.hip`) pushes into uncached fine-grained scratch on the
peer and shares only scratch and flags, which is the same memory class.

Disposition: without patch 129, RCCL stays the reduce on every preset and the two switches must not be set on
this rig. Patch 119
stays: it repairs the setup and logs the path a group reduces on, which is what made this arm checkable. A correct
in-graph reduce is the shipped kernel with a fine-grained staging buffer and large inputs left on RCCL (RAD-25),
worth at most +1.8 % on this preset; RAD-25 measured it and patch 129 carries it.

### RAD-1 — TP-split DeltaNet projections: decode +13–16 %, prefill +8–18 %, DSpark pool 206K → 431K; patch 121 (2026-11-09)

Patch 045 replicates the Qwen3.5/3.8 DeltaNet projections on every rank, a precision fix from this stack's FP16 era:
each rank reads the whole `in_proj_qkvz` (16384 × 5120) and `out_proj` (5120 × 6144) in all 48 DeltaNet layers, halves
the result and holds every head's recurrent state. `SGLANG_RDNA4_DELTANET_TP_SPLIT=1` (patch 121) returns to the
upstream head-sharded layout: 8192 × 5120 and 5120 × 3072 per rank, half of the heads' state per rank, with a tuned
GEMM config for the new `N=8192,K=5120` shape ([tune](profiling/fp8-block-gemm-tune-qwen38-tpsplit-2026-11-09.json)).
FP8 qwen38 preset, one session through a development copy of the tree, layout logged at boot
(`[RDNA4] DeltaNet projections: TP-split over 2 ranks`) ([receipts](profiling/rad1-deltanet-tpsplit-2026-11-09/)).

No speculation, decode tok/s by input tokens:

| arm | 24 | 7,331 | 58,483 | 197,326 | cold prefill tok/s at 7.3K / 58K / 197K | token pool | weights per rank |
|---|---:|---:|---:|---:|---|---:|---:|
| off1, replicated | 23.261 | 22.948 | 22.182 | 20.529 | 1,798 / 1,460 / 945 | 525,548 | 17.08 GB |
| on, TP-split | 26.891 | 26.272 | 25.340 | 23.220 | 2,125 / 1,658 / 1,024 | 735,510 | 14.52 GB |
| off2, replicated | 23.234 | 22.912 | 22.160 | 20.508 | – | 525,548 | – |

Decode +15.6 / +14.5 / +14.2 / +13.1 %: 42.99 → 37.19 ms per step at 24 tokens, −5.8 ms where RAD-13 predicted −4 ms
before the split shape was tuned. Prefill +18 / +14 / +8 %, pool +40 %. The two replicated arms agree within 0.2 %.
Capabilities 4/4 and the greedy natural-text needle grid 9/9 (to 208,296 tokens) on both layouts. Greedy text: the
replicated arms are byte-identical on 6/6 probes; split against replicated matches on 1/6, and the other five diverge
after 24–780 characters into answers of the same content, as a changed summation order does.

DSpark, the preset's default speculation:

| arm | 24 | 7,331 | 58,483 | 197,326 | token pool | needle grid |
|---|---:|---:|---:|---:|---:|---|
| replicated | 45.183 | 52.543 | 35.390 | 31.041 | 206,324 | 6/6 to 137K; the three 208K prompts exceed the pool |
| TP-split | 47.224 | 57.660 | 38.750 | 33.265 | 430,725 | 9/9 |
| replicated, completion tokens per run | 80 / 80 / 80 | 38 / 38 / 38 | 33 / 47 / 47 | 37 / 49 / 49 | | |
| TP-split, completion tokens per run | 80 / 80 / 80 | 46 / 38 / 38 | 47 / 47 / 47 | 37 / 37 / 37 | | |

Capabilities 4/4 on both. Only the 24-token point is a like-for-like pair: +4.5 % on 80 tokens in every run. The
deeper medians sit on different continuations per arm, so their ratios (+9.7 / +9.5 / +7.2 %) mix layout and text.
At 58K the 47-token runs read 35.33 / 35.39 replicated against 38.50 / 38.75 / 38.82 split. At 197K the one shared
count is 37 tokens, where the replicated cold run reads 33.56 tok/s against the split's 32.92 / 33.26 / 33.34: no
gain is established at that depth, and the replicated median (31.04) belongs to its 49-token runs. An equal count
does not prove equal text either (the replicated 38-token runs at 7.3K read 58.04 cold and 52.41 / 52.54 on cache
hits). The layout evidence for DSpark is the cycle rate: on the six-prompt identity probe every request is faster
on the split (code 91.1 against 80.5 tok/s, prose 55.1 against 44.9, the 32K-context request with its prefill 10.7
against 8.0) and the draft-and-verify cycle rate is 16.24 against 14.85 per second at accept length 4.02 against
3.94. Copy-heavy decode (five verbatim-copy targets of 1,944 characters behind a shared 24K prefix, decode-only
timing, arms replicated → split → replicated, `copyheavy-dspark-*.json`) reads 109.78 / 120.74 / 109.83 tok/s
token-weighted, +10.0 %, at the same accept length (7.74 / 7.77 / 7.74) and 12.19 / 13.44 / 12.19 cycles per second.
The two replicated arms are byte-identical on all five targets and within 0.15 % on each; the split arm copies four
of the five byte-identically to them.

Canonical sweep on the shipped preset after the change (`decode_ab`, 5-run medians, EOS, think-off;
[DSpark](qwen38-27b-fp8/decode-canonical-dspark-2026-11-09.json),
[no-spec](qwen38-27b-fp8/decode-canonical-nospec-2026-11-09.json)):

| server | 24 | 7,331 | 58,483 | 197,326 | completion tokens per run | cold 197K prefill |
|---|---:|---:|---:|---:|---|---:|
| DSpark (preset default) | 47.175 | 57.851 | 38.705 | 33.311 | 80 / 46 then 38 / 47 / 37 | 194.1 s |
| no speculation (`QWEN38_SPEC=0`) | 26.711 | 26.313 | 25.355 | 23.230 | 80 / 38 / 33 then 37 / 37 | 192.7 s (A/B arm) |

Capability probe 5/5 on the DSpark server. The DSpark row replaces 44.9 / 52.2 / 47.5 / 41.0 from 2026-11-01, and
its two deep points are lower although every arm above is faster: DSpark throughput is cycles per second times
accepted tokens per cycle, and the second factor belongs to the text. The 2026-11-01 medians sat on a 45-token
continuation that its cache-hit runs took (cold first runs: 41.2 and 30.4 tok/s); today the split layout takes a
47-token continuation at 58K and a 37-token one at 197K on all five runs, and the replicated A/B arm above split
its runs between 33 and 47 tokens at 58K and between 37 and 49 at 197K. A DSpark change is therefore read from the
cycle time and the accept length in the server log (`scripts/bench/dspark_cycle_times.py`, server booted with a
fine `--decode-log-interval`) or from a pair with byte-equal outputs, never from two canonical rows.

`cache_hit_consistency.py` (32K and 131K prompts, two cells each, the same arguments on both layouts) exits 1 on
both: 5 of 8 continuations beyond the fresh-prefill floor on the split and 7 of 8 on the replicated control, mean
first-token Δlogp 0.70 nats on both, largest 1.86 against 1.37. The hit-against-fresh divergence is this stack's
known class (#37) and does not follow the layout.

Disposition: patch 121, code default off; the `qwen38` preset exports the switch for the FP8 checkpoint and
`DELTANET_TP_SPLIT=0` restores the replicated layout. The DSpark server now accepts a 256K prompt; DSpark against
the no-spec server beyond 208K is not measured, so the 256K rule stands. A checkpoint served through
`QUANT_OVERRIDE` keeps the replicated projections until its own A/B (RAD-1b: the Quark MXFP4 checkpoint passed).
RAD-24 (no all-reduce for a replicated stage) no longer applies to this preset's DeltaNet stages.

### RAD-1b — the DeltaNet split on the Quark MXFP4 checkpoint: decode +13–15 %, prefill +13–20 % (2026-11-10)

Patch 121 left a checkpoint served through `QUANT_OVERRIDE` on the replicated DeltaNet projections until its own
A/B. This is that A/B on `amd/Qwen3.8-27B-Quark-AWQ-MXFP4` (comparison input): qwen38 preset without speculation,
live tree, `SGLANG_RDNA4_DELTANET_TP_SPLIT=1` then `0` in one session
([receipts](profiling/rad1-mxfp4-deltanet-split-2026-11-09/)):

| arm | 24 | 7,331 | 58,483 | 197,326 input tokens | cold prefill, 7.3K / 58K / 197K | token pool | weights per rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| split | 34.26 | 33.61 | 31.82 | 28.37 | 958 / 854 / 646 tok/s | 1,091,094 | 9.10 GB |
| replicated | 29.90 | 29.60 | 28.00 | 25.22 | 800 / 728 / 572 tok/s | 953,836 | 10.55 GB |
| split over replicated | +14.6 % | +13.5 % | +13.6 % | +12.5 % | +19.7 / +17.3 / +12.9 % | +14.4 % | −1.45 GB |

One order only. The split arm booted first, the position that measures slow (one of its three 24-token runs reads
29.8 against 34.3; the median is not affected), and the replicated arm reproduces the RAD-11c live-tree numbers
(29.90 / 29.56 / 27.99 / 25.23, prefill 799 / 726 / 571). The step falls from 33.5 to 29.2 ms at 24 tokens.
Capabilities 4/4 on both arms (video skipped); greedy needle 9/9 to 208,296 tokens on the split arm
([receipt](quality/rad1-mxfp4-split-natural-greedy.json)). Greedy identity between the layouts: 2 of 6 probes match
to the token (132 and 181 tokens), four diverge after 146–1,002 characters (`identity-compare.json`), as for every
layout change that reorders a sum.

Disposition: the `qwen38` preset exports the split for `QUANT_OVERRIDE=quark` as well; `DELTANET_TP_SPLIT=0` restores
the replicated layout and every other override keeps it. MXFP4 without speculation is 1.28× this stack's FP8
canonical row at 24 tokens and 1.4–1.5× behind radiance's 51.6 / 50.8 / 47.4 / 41.0, from 1.6–1.7×.

### RAD-22 — native HIP W8A16 GEMV for the one-row block-FP8 linears: decode +7–8 %; patch 122, in the qwen38 FP8 preset (2026-11-10)

One no-spec decode step of the FP8 Qwen3.8 runs 256 block-FP8 linears per rank at one row. The Triton path quantises
the bf16 activation per token group and feeds a W8A8 GEMM whose tile is laid out for 16 rows.
`fp8_gemv_hip.cu` (written after radiance's `r4d_gemm_fp8a16_nt_m1`, Apache-2.0, attribution in the file header)
reads the bf16 activation directly: one output row per wave, `v_cvt_pk_f32_fp8` weight decode, one fp32 block scale
per lane, no activation quantiser. `SGLANG_RDNA4_FP8_GEMV=1` routes a dense 128 × 128 block-FP8 linear to it when the
input is one bf16 row; every other shape keeps the Triton path
([receipts](profiling/rad22-fp8-gemv-2026-11-09/), `scripts/bench/bench_fp8_gemv_hip.py`, `scripts/build_fp8_gemv.sh`).

Kernel, cold weights (320 MiB of copies rotated inside a HIP graph), the six linears of one step per rank:

| layout | quantiser + Triton GEMM | native GEMV | graph replay, same order |
|---|---:|---:|---:|
| replicated DeltaNet shapes | 28.14 ms | 24.46 ms | 27.92 → 24.87 ms |
| TP-split DeltaNet shapes (the preset) | 24.09 ms | 20.31 ms | 23.40 → 20.65 ms |

Exactness: 64 check rows (every finite E4M3 code, ragged N and K, each rows-per-wave variant) within 2 ULP of the fp64
product. Against the product with the unquantised activation the GEMV sits at 0.16 % relative error and the W8A8
path at 2.5–2.6 %: the activation quantiser's error is gone. Hook preflight on one card
(`scripts/test/preflight_fp8_gemv_hook.py`): the GEMV is taken for a one-row
2-D or 3-D input and not for two rows (bit-identical to the switch off), bias and leading dimensions exact, graph
replay equal to eager.

Serving, FP8 qwen38 preset on the patch-121 layout, one session through a development copy of the tree, no
speculation, decode tok/s by input tokens:

| arm | 24 | 7,331 | 58,483 | 197,326 | cold prefill tok/s at 7.3K / 58K / 197K |
|---|---:|---:|---:|---:|---|
| off1 | 26.684 | 26.242 | 25.333 | 23.210 | 2,124 / 1,657 / 1,024 |
| on | 28.927 | 28.393 | 27.359 | 24.912 | 2,123 / 1,657 / 1,025 |
| off2 | 26.703 | 26.212 | 25.317 | 23.194 | – |

+8.4 / +8.3 / +8.0 / +7.4 % against the mean of the two off arms, 37.5 → 34.6 ms per step at 24 tokens, as the
graph-replay column predicts. Prefill is
unchanged: more than one row stays on the GEMM. Capabilities 4/4, greedy needle grid 9/9 to 208,296 tokens. Greedy
text: the two off arms are byte-identical on 6/6 probes, on against off on 3/6 (different arithmetic, as above).

DSpark is not reached: 47.170 / 57.754 / 38.679 / 33.203 with the switch against 47.166 / 48.933 / 38.693 / 33.173
without (the 7.3K runs read 46.6 / 57.8 / 57.8 against 46.6 / 57.7 / 48.9, three continuations of which two are
38 tokens long; the other depths agree within 0.5 % per run), byte-identical on 6/6 probes and on the lengths of
the nine needle answers, accept length 3.59 against 3.56. The verify
pass is a multi-row forward and keeps the GEMM, so the preset's speculative path gains nothing from a one-row
kernel; a W8A16 kernel for the verify's row count is the open follow-up (RAD-22b in `experiments/queue.json`).

Disposition: patch 122, code default off. `scripts/setup.sh` builds the extension; without it or without the switch
the Triton path serves unchanged. The FP8 qwen38 preset exports the switch since the stack confirmation below.

### RAD-5a — GemmaRMSNorm on the one-launch Triton kernels: decode +10–13 %, prefill +5–9 %; patch 123, in the qwen38 FP8 preset (2026-11-10)

Qwen3.5/3.8 normalise with `GemmaRMSNorm`, 129 calls per decode step per rank. Upstream gates its one-launch Triton
Gemma kernels (plain, and residual add + norm in one read) behind aiter, so `forward_hip` fell to the native chain
here: ten torch launches per call (cast, pow, mean, add eps, rsqrt, mul, weight cast, 1 + w, mul, cast back).
`SGLANG_RDNA4_TRITON_GEMMA_RMSNORM=1` takes the Triton kernels without aiter; an empty batch keeps the native path
([receipts](profiling/rad5a-gemma-rmsnorm-2026-11-09/), `scripts/test/preflight_gemma_rmsnorm.py`).

Preflight on one card: the plain norm is bit-identical to native on every shape (one row, several rows, 3-D,
row-strided view, the 256-wide head norm). The fused read differs on 21–22 % of the elements, by 1 ULP at decode and
verify row counts and at most 2 ULP on an 8,192-row prefill chunk: it normalises the fp32 residual sum, native the
bf16-rounded one. The residual it hands on is bit-identical and its distance from the fp64 norm matches native's
(0.16–0.17 %). 129 norms in a HIP graph: 4.22 → 0.45 ms per step per rank, replay equal to eager on both.

Serving, FP8 qwen38 preset on the patch-121 layout, one session through a development copy of the tree, no
speculation, decode tok/s by input tokens:

| arm | 24 | 7,331 | 58,483 | 197,326 | cold prefill tok/s at 7.3K / 58K / 197K |
|---|---:|---:|---:|---:|---|
| off1 | 26.701 | 26.260 | 25.191 | 23.193 | 2,123 / 1,658 / 1,025 |
| on | 30.177 | 29.660 | 28.363 | 25.614 | 2,316 / 1,783 / 1,072 |
| off2 | 26.718 | 26.287 | 25.381 | 23.222 | 2,125 / 1,658 / 1,024 |

+13.0 / +12.9 / +12.2 / +10.4 % against the mean of the two off arms, 37.4 → 33.1 ms per step at 24 tokens; cold
prefill +9.0 / +7.6 / +4.6 %. Capabilities 4/4, greedy needle grid 9/9 to 208,296 tokens on both. Greedy text: the two
off arms are byte-identical on 6/6 probes, on against off on 2/6 (the fused read's ULP differences).

With DSpark, switch on against off:

| arm | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| on, median | 55.463 | 62.635 | 54.678 | 35.199 |
| on, completion tokens per run | 80 / 80 / 80 | 38 / 38 / 38 | 33 / 33 / 33 | 37 / 37 / 37 |
| off, median | 47.104 | 57.665 | 38.693 | 33.209 |
| off, completion tokens per run | 80 / 80 / 80 | 46 / 38 / 38 | 47 / 47 / 47 | 37 / 37 / 37 |

The medians at 24 tokens, 7.3K and 197K sit on runs of equal token count (80, 38, 37): +17.7 / +8.6 / +6.0 %. The
58K medians sit on a 33- and a 47-token continuation and are not a pair. The text differs between the arms (2/6
probes identical), so equal counts are not equal text, and the single copy-heavy sample (30.3 against 21.3 tok/s)
moves with the accept length: the cycle time on forced equal-length output is measured in the stack confirmation.
Capabilities 4/4 and needle 9/9 on both DSpark arms.

Disposition: patch 123, code default off. The FP8 qwen38 preset exports the switch since the stack confirmation
below; other presets whose model normalises with `GemmaRMSNorm` opt in after their own capability pass.

### RAD-23 — one-launch bf16 GEMV for the DeltaNet `in_proj_ba`: decode +2–4 %; patch 124, in the qwen38 FP8 preset (2026-11-10)

The DeltaNet `in_proj_ba` is the one projection the FP8 checkpoint leaves unquantised: 96 × 5120 bf16 (48 × 5120 per
rank on the TP-split layout), 1 MB. rocBLAS serves it with a tiled GEMM whose launch costs 30 µs, 48 times per decode
step per rank. `SGLANG_RDNA4_SKINNY_BA_GEMV=1` routes 2-D bf16 inputs of at most 16 rows without a bias (decode and
the DSpark verify rows) to one Triton launch that accumulates in fp32 in a fixed order; every other call keeps the
torch linear ([receipts](profiling/rad23-ba-gemv-2026-11-09/), `scripts/test/preflight_skinny_ba_gemv.py`).

Preflight on one card: the same fp64 error as the torch linear on every shape (0.16–0.17 %), bit-identical to it on
synthetic activations at 1, 2 and 9 rows and 1 ULP apart on 0.13 % of the outputs at 16; a row's bits do not depend
on the row count or on strided views. 48 launches in a HIP graph over 306 distinct weights (larger than the 64 MB
cache): 29.7 → 7.5 µs each, 1.07 ms per step per rank, replay equal to eager. Tile sweep: 4 × 1024 reads 5.3 µs
against the shipped 8 × 512 at 7.3, 0.1 ms per step and below what a serving A/B resolves, so the measured tile ships.

Serving, FP8 qwen38 preset on the patch-121 layout, one session through a development copy of the tree, no
speculation, decode tok/s by input tokens:

| arm | 24 | 7,331 | 58,483 | 197,326 | cold prefill tok/s at 7.3K / 58K / 197K |
|---|---:|---:|---:|---:|---|
| off1 | 26.725 | 26.286 | 25.334 | 23.066 | 2,121.9 / 1,658.5 / 1,025.2 |
| on | 27.516 | 26.857 | 26.259 | 23.810 | 2,121.9 / 1,657.9 / 1,025.1 |
| off2 | 26.733 | 26.267 | 25.346 | 23.208 | 2,122.9 / 1,657.6 / 1,024.7 |

+2.9 / +2.2 / +3.6 / +2.9 % against the mean of the two off arms, 37.41 → 36.34 ms per step at 24 tokens: the
1.07 ms the preflight measured. Capabilities 4/4, greedy needle grid 9/9 to 208,296 tokens on both. Greedy text: the
two off arms are byte-identical on 6/6 probes, on against off on 2/6. The preflight compared 510 outputs at one row
and a decode step computes 4,608. On recorded activations (`scripts/test/skinny_ba_gemv_recorded.py`: 1,024 final
hidden states of served generations against each layer's checkpoint weight, 4.7 M outputs; the final hidden state
stands in for the per-layer inputs) 0.044 % of the outputs differ from the torch linear, at one row and at nine: 2 per
decode step. 120 of the 2,098 are more than 1 ULP apart, the largest 300; the kernel is the side closer to the fp64
product on 1,894 and torch on 204, with a relative error of 0.1409 % on both. Against a tolerance anchored on the
fp64 product (half a bf16 ULP of it plus 64 × eps32 × Σ|xᵢwᵢ|) neither side has an output outside it, the worst at
0.99 of the tolerance on both. The 120 outputs more than 1 ULP apart are cancellations (|output| at most 7 × 10⁻⁶ of
Σ|xᵢwᵢ|), and there the kernel is the closer side on 118 (`recorded-activations.json`).

With DSpark, switch on against off:

| arm | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| on, median | 57.640 | 58.695 | 39.317 | 33.663 |
| on, completion tokens per run | 80 / 80 / 80 | 38 / 38 / 38 | 47 / 47 / 47 | 37 / 37 / 37 |
| off, median | 47.074 | 57.708 | 38.650 | 33.204 |
| off, completion tokens per run | 80 / 80 / 80 | 46 / 38 / 38 | 47 / 47 / 47 | 37 / 37 / 37 |

Every median sits on runs of equal token count: +22.4 / +1.7 / +1.7 / +1.4 %. The 24-token pair is accept length, not
step time: the server log reads a 58.5 ms cycle on against 59.6 off at short context and 74.5 against 75.6 at 58K
(`dspark-cycle-times.json`, default log interval, 8 and 2 windows), so the cycle is about 1.1 ms shorter at both
depths and the rest of the 24-token gain is a continuation the drafter predicts better (2/6 probes identical between
the arms, copy-heavy 25.5 against 21.3 tok/s, mean accept length 3.92 against 3.54). Capabilities 4/4 and needle 9/9
on both DSpark arms.

Disposition: patch 124, code default off. The FP8 qwen38 preset exports the switch since the stack confirmation
below.

### Patches 122–124 together — decode +24–28 %, DSpark cycle 7–11 % shorter; qwen38 FP8 preset default (2026-11-10)

The three one-row decode kernels (patch 122 W8A16 GEMV, patch 123 Triton Gemma norm, patch 124 `in_proj_ba` GEMV)
were each measured alone. One session on the patch-121 preset measures them together
([receipts](profiling/rad-stack-confirm-2026-11-10/)): no speculation off → on → off, then DSpark on → off, then the
DSpark cycle time on three layouts. Decode tok/s by input tokens, 5-run medians, think-off, EOS:

| arm, no speculation | 24 | 7,331 | 58,483 | 197,326 | cold prefill tok/s at 7.3K / 58K / 197K |
|---|---:|---:|---:|---:|---|
| off1 | 26.685 | 26.291 | 25.319 | 23.218 | 2,121.4 / 1,658.1 / 1,025.5 |
| on | 34.297 | 33.645 | 32.144 | 28.689 | 2,333.5 / 1,783.6 / 1,072.3 |
| off2 | 26.711 | 26.304 | 25.510 | 23.205 | not measured |

+28.5 / +27.9 / +26.5 / +23.6 % against the mean of the two off arms; prefill +10.0 / +7.6 / +4.6 %. The step at 24
tokens goes from 37.45 to 29.16 ms. The single-switch A/Bs measured 2.9, 4.3 and 1.1 ms, so the three add up with
nothing lost between them. KV pool 735,510 tokens on every arm. Radiance's FP8 arm reads 35.4 / 35.0 / 33.7 / 30.4
on the same sweep: the gap without speculation is 3–6 %, from 1.3×.

Gates on the stack arm: capabilities 5/5 (4/4 on the control, video probe not run there), greedy needle 9/9 to
208,296 tokens, cache-hit consistency inside the control's band (6/8 turns beyond the fresh floor, first-token delta
at most 1.10 nats, against 5/8 and 1.86 on the control). Greedy text: the two off arms are byte-identical on 6/6
probes, on against off on 1/6, the fp32 accumulation order of three kernels.

DSpark, pool 430,725 on both arms:

| arm | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| on, median | 51.145 | 63.852 | 55.732 | 35.666 |
| on, completion tokens | 80 | 38 | 33 | 37 |
| off, median | 47.106 | 57.786 | 38.701 | 33.271 |
| off, completion tokens | 80 | 38 (one run 46) | 47 | 37 |

The 58K pair decodes two different continuations and is not a step-time delta. Cycle time from the server log on a
forced 256-token greedy ladder (trimmed mean ms per cycle × mean accept length, `cycle-times.json`):

| layout | 24 | 7,331 | 58,483 | 197,326 | pool |
|---|---:|---:|---:|---:|---:|
| replicated DeltaNet, switches off | 63.3 × 2.77 | 71.4 × 2.91 | 77.5 × 2.91 | 97.6 × 3.06 | 206,324 |
| patch 121, switches off | 57.1 × 2.85 | 64.8 × 2.96 | 71.0 × 2.99 | 91.0 × 2.52 | 430,725 |
| patch 121, switches on | 50.8 × 2.81 | 58.6 × 2.89 | 64.8 × 3.14 | 85.0 × 2.63 | 430,725 |

The cycle is 6.0–6.3 ms shorter at every depth (11 / 9 / 9 / 7 %), less than the 8.3 ms of the plain step because the
verify pass is multi-row and keeps the Triton W8A8 GEMM. Copy-heavy decode on the four targets with identical output:
+10.2 to +12.2 % (131.1 → 147.1, 129.9 → 143.3, 126.5 → 139.4, 133.6 → 147.2 tok/s); the fifth target diverges and is
not compared. Capabilities 5/5 and needle 9/9 on the DSpark stack arm; greedy text on against off 2/6.

Disposition: `scripts/launch.sh` exports the three switches for the FP8 `qwen38` preset (`FP8_GEMV=0`,
`TRITON_GEMMA_RMSNORM=0`, `SKINNY_BA_GEMV=0` restore the previous kernels one by one). Code defaults stay off, and a
build served through `QUANT_OVERRIDE` keeps the previous kernels until its own gate.

The canonical sweep on the shipped preset, bare `scripts/launch.sh qwen38` with and without `QWEN38_SPEC=0`
([receipts](qwen38-27b-fp8/decode-canonical-nospec-2026-11-10.json)), repeats the session: no speculation
34.270 / 33.615 / 32.129 / 28.715, DSpark 51.051 / 63.740 / 55.892 / 35.672 on the same 80 / 38 / 33 / 37-token
continuations, cold prefill 2,331 / 1,784 / 1,073 and 2,276 / 1,753 / 1,066 tok/s, capabilities 5/5. These are the
README and results.json rows.

### RAD-15 study — an int8 copy of the LM head leaves a proven candidate window; 4-bit and 2-bit windows are statistical only (2026-11-10)

The LM head is one rocBLAS GEMM over 124,160 × 5,120 bf16 rows per rank, 2.3–2.5 ms of a 36 ms step. The study asks
whether a cheaper pass over a low-bit copy can pick candidates that an exact rerank on the bf16 rows then settles,
with a window that is a proof and not a rate (`scripts/bench/lm_head_capture.py`, `lm_head_lowbit_study.py`,
[receipt](profiling/rad15-lm-head-study-2026-11-10/study.json)). Head inputs: 4,873 final hidden states captured from
20 served generations (code, prose, JSON, SQL, tables, German, Chinese, Japanese; 3,737 greedy steps and 1,136
sampled). The recomputed bf16 arg-max equals the served token on every greedy step. Top logit p50 26.4; top-1 minus
top-2 is 0.75 at p10 and 7.4 at p50; 38 steps tie at the top in bf16.

A candidate is a row whose upper bound reaches the best lower bound (the 20th best for a top-20 window). Proven
bound: Cauchy–Schwarz over 128-column groups or the group L1 form, whichever is smaller, plus an arithmetic slack and
one bf16 ULP. Statistical bound: six standard deviations of an isotropic error. Candidates over both ranks:

| code | bits per weight | GiB per rank | largest logit error | proven arg-max window p50 / p99 / max | proven top-20 window p50 / p99 / max | 6σ arg-max window p99 / max |
|---|---:|---:|---:|---|---|---|
| int8, one scale per row | 8.00 | 0.59 | 0.44 | 2 / 66 / 710 | 97 / 2,071 / 6,299 | 3 / 7 |
| int8, per row per 128 columns | 8.13 | 0.60 | 0.13 | 1 / 19 / 164 | 55 / 421 / 870 | 3 / 5 |
| int8, per row per 32 columns | 8.50 | 0.63 | 0.08 | 1 / 13 / 86 | 46 / 248 / 445 | 3 / 5 |
| E4M3, 128 × 128 blocks | 8.00 | 0.59 | 0.56 | 7 / 7,605 / 36,609 | 2,378 / 72,821 / 102,054 | 5 / 12 |
| int4, per row per 32 columns | 4.50 | 0.33 | 2.16 | 114,022 / all / all | all | 30 / 241 |
| int2, per row per 32 columns | 2.50 | 0.19 | 11.86 | all | all | 94,236 / 115,703 |

No served token fell outside any window in 4,873 steps. The int4 error reaches 11 isotropic standard deviations (15
with 128-column scales), so its 6σ window is a rate and not a proof; the proven int4 window is the whole shard.
Keeping the 64 or 256 heaviest activation columns in bf16 shrinks the int8 window by at most 11 %.

Stage costs on one card, per rank, in µs: bf16 head 2,549 (rocBLAS, 499 GB/s); the patch-122 W8A16 kernel over the
int8 bytes 1,002 (635 GB/s), over half the bytes 504, over a quarter 257; bound 38; `topk` 121–123 at any size; exact
rerank 34 / 38 / 68 / 201 / 1,049 at 64 / 256 / 1,024 / 4,096 / 16,384 rows; scatter 7–8.

| path | fast path µs | window fits | expected µs | saving per step, µs |
|---|---:|---:|---:|---:|
| int8 per 128 columns, proven window, 256 rows reranked | 1,135 | 100 % | 1,135 | 1,414 |
| same, 1,024 rows (covers the proven top-20 window) | 1,167 | 100 % | 1,167 | 1,382 |
| E4M3 blocks, proven window, 1,024 rows | 1,167 | 84.5 % | 1,562 | 987 |
| int4 per 32 columns, 6σ window, 256 rows | 598 | 100 % | 598 | 1,951 |

A failed window costs one bf16 head pass. The 4-bit row is timed as the E4M3 kernel over half the bytes, not as a
4-bit kernel.

Disposition: the gate (a proven window worth 0.7 ms or more per step) is met by the int8 code with one scale per row
per 128 columns: 1.4 ms of a 36.3 ms step. That is the head to build, with the bf16 head as the fallback when the
certificate fails. The 4-bit head would save 0.55 ms more and has no proof, so it stays out.

### RAD-16 — the target verify is 79–86 % of the DFlash2 cycle and 67–77 % of DSpark's; its growth with depth is the prefix read (2026-11-10)

Where a speculative cycle goes on the FP8 `qwen38` preset with patches 122–124 on
([receipts](profiling/rad16-spec-cycle-anatomy-2026-11-10/)). DFlash2 (tcclaviger FP8 drafter, 8 verify rows) and
DSpark (9 verify rows), one boot each for rates and one with a cycle timing diagnostic that waits for the device
after every stage (`SGLANG_RDNA4_SPEC_CYCLE_TIMING=1`, a dev-tree hook, off on every rate arm). Rates come from the
server's decode-batch lines (`scripts/bench/spec_cycle_report.py`), stage times from the timed boot; the two are
never mixed. Ladder: 400 forced tokens, T 1.0 / top-p 0.95 / top-k 20. The forced greedy ladder of the same boots
reads 0.4–0.8 ms shorter (45.9 / 48.1 / 54.1 / 74.4 and 50.2 / 57.8 / 63.8 / 84.2 ms). The report splits the log on
newlines only: an earlier reading counted the boot section's bare carriage returns as lines, took every slice 60–76
lines early and labelled the tail of the greedy ladder as the sampled one; the rows below are the re-read.

| by input tokens | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| plain step, ms (no speculation, stack confirmation) | 29.2 | 29.7 | 31.1 | 34.9 |
| DFlash2 cycle, ms × accept length | 46.3 × 2.69 | 48.5 × 1.70 | 54.6 × 1.68 | 74.8 × 1.70 |
| DFlash2 cycle / plain step | 1.59 | 1.63 | 1.75 | 2.14 |
| DSpark cycle, ms × accept length | 51.0 × 2.67 | 58.6 × 2.79 | 64.4 × 3.08 | 84.9 × 2.33 |
| DSpark cycle / plain step | 1.75 | 1.97 | 2.07 | 2.44 |
| DFlash2, canonical sweep tok/s | 66.5 | 76.7 | 65.8 | 48.5 |
| DSpark, canonical sweep tok/s | 51.2 | 63.9 | 55.7 | 35.7 |

Stage times on the timed boots, ms per cycle, mean of the two ranks:

| stage | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DFlash2 target verify | 38.2 | 39.2 | 45.2 | 65.3 |
| DFlash2 draft forward | 6.3 | 7.5 | 7.5 | 7.6 |
| DFlash2 draft KV append | 1.1 | 1.1 | 1.1 | 1.1 |
| DFlash2 everything else inside the cycle | 1.7 | 1.7 | 1.7 | 1.8 |
| DFlash2 cycle | 47.3 | 49.6 | 55.5 | 75.8 |
| DSpark target verify | 39.2 | 40.2 | 46.1 | 66.5 |
| DSpark draft propose | 9.5 | 16.2 | 16.2 | 16.3 |
| DSpark draft KV commit | 1.8 | 1.8 | 1.8 | 1.8 |
| DSpark everything else inside the cycle | 1.5 | 1.5 | 1.6 | 1.6 |
| DSpark cycle | 51.9 | 59.7 | 65.7 | 86.2 |

Three costs stand out. The verify pass costs 9–10 ms more than a plain step at 24 tokens (38.2 and 39.2 against
29.2): its 8–9 rows keep the quantiser and the Triton W8A8 GEMM that patch 122 replaced for one row (RAD-22b). The
verify grows by 27.1 ms (DFlash2) and 27.4 ms (DSpark) from 24 tokens to 197K where a plain step grows by 5.7: the
prefix stage reads the K/V prefix once per query head (RAD-27). DSpark's draft propose steps from 9.5 to 16.2 ms
between 24 tokens and 7.3K and is flat after that. Selector, accept, mask and commit stages together stay under
2 ms. With a verify at the price of a plain step the DFlash2 cycle would read 38.2 ms at 24 tokens and 45.4 at 197K
(1.31× and 1.30×); radiance reads 37 and 41.

In the canonical sweep the first of five DFlash2 runs at a depth is slower than its repeats (63.4 against 76.7 tok/s
at 7.3K, 49.6 against 65.8 at 58K, 39.9 against 48.5 at 197K); the medians above are the repeats.

Disposition: the gate (cycle at most 1.3× a plain step) fails at every depth, 1.59–2.14× for DFlash2. No change
ships from the anatomy itself. The order of work is the verify prefix stage (RAD-27), the multi-row verify GEMM
(RAD-22b), then DSpark's draft propose step.

### RAD-17 — a tiled Triton top-k ties `torch.topk` on the DFlash2 selector shape; no kernel (2026-11-10)

The server warns that the DFlash2 selector's `torch.topk` fallback roughly halves throughput. On the selector shape
(top 16 of 124,160 shard logits, 7 rows, recorded hidden states) it does not
(`scripts/bench/bench_dflash2_head_topk.py`, [receipt](profiling/rad17-dflash2-topk-kernel-2026-11-10/kernel-bench.json)):

| stage, µs in a HIP graph | time |
|---|---:|
| head product, 1 / 7 / 8 / 9 rows | 2,561 / 2,810 / 2,846 / 2,866 |
| `torch.topk` after the head | 54.2 |
| tiled Triton top-k, best exact arm (256-row tiles, 32 per program) | 51.8 |
| tiled Triton top-k, other arms | 64.5–1,241 |
| `lilicorr_topk_lse` | 288.9 |
| verify arg-max, 8 × 248,320 | 47.2 |

Every Triton arm returns the same values as `torch.topk` on 4,872 rows; indices differ only inside ties (922 rows tie
at the k boundary, 4,000 inside the top 16), and the comparator flags a planted wrong index.

Disposition: `torch.topk` stays and no top-k kernel is written: 54 µs of a 46 ms cycle, and the best exact kernel
saves 2.4 µs. The cost on that path is the head product.

### RAD-27 — GQA-grouped verify prefix stage: speculative cycle −21–24 % at 197K, −5–6 % at 58K, +1–2 % below 8K; patch 125, qwen38 FP8 preset default (2026-11-10)

The target verify read the K/V prefix once per query head: six times per KV head on the two-rank Qwen3.8-27B target
(12 query heads over 2 KV heads per rank). Patch 125 adds a prefix stage with one program per (sequence, block of
query heads sharing a KV head, split) that packs heads × rows into one dot tile
(`kernels/ops/attention/verify_gqa_rdna4.py`, `SGLANG_RDNA4_VERIFY_GQA=1`). It writes the per-head scratch layout,
so the combine stage is unchanged; only the topk == 1 target verify takes it, the draft worker and the short-extend
route keep the per-head stage, and a shape it does not pack falls back to that stage. Kernel level
([receipts](profiling/rad27-verify-gqa-kernel-2026-11-10/)), 16 layers at 8 rows in a HIP graph over the static
`kv_indices` buffer: 27.7 → 9.9 ms at 197,326 prefix tokens, 7.5 → 3.5 ms at 58,483, 1.35 → 1.30 ms at 7,331,
0.47 → 1.08 ms at 24; cosine against an fp32 reference 0.99867 at the worst of six points on both stages. The verify
runs in one captured graph, so one geometry (6 heads per program, 64 splits, 64-row tile) serves every depth.

Serving A/B on the FP8 `qwen38` preset with patches 122–124 on, one session, per-head → grouped → grouped → per-head
for each of DFlash2 (tcclaviger FP8 drafter, 8 verify rows) and DSpark (9 rows)
([receipts](profiling/rad27-verify-gqa-serving-2026-11-10/)). Cycle time and accept length come from the server's
decode-batch lines on the sampled 400-token ladder (T 1.0 / top-p 0.95 / top-k 20), mean of the two boots per side
(they agree within 0.5 %); stage times come from one timed boot of the grouped side against the RAD-16 timed boots.

| by input tokens | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DFlash2 cycle, ms | 46.2 → 47.0 (+1.6 %) | 48.5 → 49.0 (+1.2 %) | 54.5 → 51.2 (−6.1 %) | 74.8 → 57.1 (−23.6 %) |
| DSpark cycle, ms | 50.9 → 51.7 (+1.7 %) | 58.4 → 59.1 (+1.1 %) | 64.5 → 61.1 (−5.3 %) | 85.0 → 67.2 (−20.9 %) |
| DFlash2 cycle / plain step | 1.58 → 1.61 | 1.63 → 1.65 | 1.75 → 1.64 | 2.15 → 1.64 |
| DSpark cycle / plain step | 1.74 → 1.77 | 1.97 → 1.99 | 2.07 → 1.96 | 2.44 → 1.93 |
| DFlash2 target verify stage, ms | 38.2 → 39.1 | 39.2 → 39.8 | 45.2 → 41.8 | 65.3 → 47.7 |
| DSpark target verify stage, ms | 39.2 → 39.9 | 40.2 → 40.8 | 46.1 → 42.8 | 66.5 → 48.7 |
| DFlash2 accept length, two boots → two boots | 2.59 / 2.45 → 2.65 / 2.45 | 1.45 / 1.65 → 1.92 / 2.25 | 1.70 / 2.23 → 2.79 / 1.68 | 2.00 / 2.23 → 1.75 / 1.58 |
| DSpark accept length, two boots → two boots | 2.50 / 2.65 → 2.62 / 2.75 | 2.77 / 2.56 → 2.70 / 2.33 | 2.56 / 2.60 → 3.05 / 2.70 | 2.12 / 2.02 → 2.33 / 2.35 |
| DFlash2 canonical sweep, tok/s | 66.2 → 65.5 | 76.4 → 75.9 | 65.7 → 70.0 | 48.5 → 72.1 |
| DSpark canonical sweep, tok/s | 51.0 → 50.3 | 63.9 → 63.2 | 55.7 → 58.9 | 35.6 → 45.1 |

The verify's growth from 24 tokens to 197K falls from 27.1 to 8.6 ms (DFlash2) and from 27.4 to 8.8 ms (DSpark); a
plain step grows by 5.7. Below 8K tokens the cycle is 0.6–0.9 ms longer: the grouped tile is sized for the long
prefix and the captured graph holds one geometry. Accept length moves by up to 1.1 between two boots of the same
side (sampled continuations); its mean over depths and boots is 2.04 → 2.13 for DFlash2 and 2.47 → 2.60 for DSpark,
so the stage does not cost acceptance. The sweep rows are one boot per side and move with the accepted length of
each 80-token continuation as well as with the cycle; the cycle rows are the A/B.

Quality on the grouped side, both algorithms: capabilities 5/5, greedy needle 9/9 to 197K
([DFlash2](quality/rad27-dflash-on1-natural-greedy.json), [DSpark](quality/rad27-dspark-on1-natural-greedy.json)),
and the forced greedy ladder starts with the per-head side's text at all four depths.

Disposition: adopted as patch 125. Code default off; the FP8 `qwen38` preset exports `SGLANG_RDNA4_VERIFY_GQA=1`
(`VERIFY_GQA=0` restores the per-head stage). The verify still costs 10–11 ms more than a plain step at 24 tokens
and 13–14 ms at 197K: the multi-row quantising GEMM (RAD-22b) is next on that stage, DSpark's draft propose step
(RAD-28, below) next on the cycle.

### RAD-28 — DSpark windowed draft layers through the split-KV stage: speculative cycle −11–12.5 % from 7.3K on, −1.7 % at 24 tokens; patch 126, qwen38 FP8 preset default (2026-11-10)

The DSpark drafter's block forward is a verify batch of 8 rows over five causal 2048-token sliding-window layers
(10 query heads over 2 KV heads per rank, head_dim 256). The split-KV verify entry declined every windowed layer, so
the draft walked its window serially per (sequence, head) in the extend kernel, whose tiles are sized for prefill
rows; RAD-16 put the propose stage at 9.5 ms at 24 tokens and 16.2 ms from 7.3K on. Patch 126 gives the split stage
the extend kernel's window rule (`kernels/ops/attention/verify_splitkv.py`, `SGLANG_RDNA4_SPLITKV_WINDOW=1`, split
count `SGLANG_RDNA4_SPLITKV_WINDOW_SPLITS`). `can_handle()` takes a windowed layer only when the row count fits the
first K tile and does not exceed the window, so the keys the window drops stay in the first tile of split 0. No
backend change: the backend already hands a windowed layer its window buffers. The target and the non-causal DFlash2
drafter never reach the rule. Kernel level ([receipts](profiling/rad28-draft-window-kernel-2026-11-10/)), five
layers at 8 rows over a 24 / 512 / 2048-token window: extend kernel 0.39 / 3.22 / 10.32 ms, windowed split stage at
16 splits 0.13 / 0.14 / 0.18 ms; cosine against an fp32 reference that applies the window rule about 0.9990 on random
and planted windows on both kernels (an unmasked read gives 0.26–0.32). The extend kernel's growth from 24 to 2048
tokens (9.9 ms) covers the 6.7 ms the propose stage grows in serving.

Serving A/B on the FP8 `qwen38` DSpark preset with patches 122–125 on both sides, one session, extend → split →
split → extend plus one timed boot per side ([receipts](profiling/rad28-draft-window-serving-2026-11-10/)). Cycle
time and accept length come from the server's decode-batch lines on the sampled 400-token ladder (T 1.0 / top-p
0.95 / top-k 20), mean of the two boots per side (they agree within 0.7 %); stage times come from the timed boots.

| by input tokens | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DSpark cycle, ms | 51.7 → 50.8 (−1.7 %) | 59.1 → 51.7 (−12.5 %) | 61.1 → 53.7 (−12.1 %) | 67.3 → 59.9 (−11.0 %) |
| DSpark cycle / plain step | 1.77 → 1.74 | 1.99 → 1.74 | 1.96 → 1.73 | 1.93 → 1.72 |
| draft propose stage, ms | 9.4 → 8.5 | 16.2 → 8.5 | 16.2 → 8.5 | 16.2 → 8.6 |
| target verify stage, ms | 40.0 → 40.0 | 40.9 → 41.0 | 42.8 → 42.9 | 48.8 → 48.8 |
| accept length, sampled, two boots → two boots | 2.59 / 2.35 → 2.62 / 2.48 | 2.62 / 2.55 → 2.87 / 2.55 | 2.54 / 2.17 → 2.45 / 2.80 | 2.44 / 2.09 → 1.92 / 2.10 |
| accept length, forced greedy ladder, one prompt | 3.02 → 2.55 | 3.49 → 3.20 | 3.44 → 3.08 | 3.00 → 3.00 |
| canonical sweep, tok/s | 50.3 → 50.9 | 63.2 → 72.5 | 58.6 → 67.0 | 45.0 → 50.7 |

The propose stage no longer grows with the prompt: 8.5 ms at every depth, of which the five windowed layers are now
a small part. The sampled accept length reads 2.42 → 2.47 as a mean over depths and boots, but the forced greedy
ladder read it lower with the split stage at three of four depths, on one prompt per depth. One greedy prompt
cannot separate a numerics effect on the drafter from the path a continuation takes, so the accept length was
re-measured on the installed patch with `scripts/bench/spec_accept_probe.py`: 24 temperature-0 prompts of 300 output
tokens (16 short tasks at 28–74 input tokens, four documents at 5.6–8.2K, four at 38–69K), the verify count read
per request from the server (`return_spec_tokens_details`), extend → split → extend in three boots.

| accept length, greedy, tokens per verify | extend kernel | windowed split stage | ratio (95 % over prompts) |
|---|---:|---:|---:|
| 16 short tasks | 3.675 | 3.670 | 0.998 (0.967–1.031) |
| 4 documents, 5.6–8.2K tokens | 4.412 | 4.240 | 0.961 (0.897–1.021) |
| 4 documents, 38–69K tokens | 3.931 | 3.888 | 0.989 (0.982–1.000) |
| all 24, 7,077 tokens | 3.821 (1,852 verifies) | 3.789 (1,868 verifies) | 0.991 (0.968–1.017) |
| 4 documents, 190K tokens (own session) | 3.468 (346 verifies) | 3.458 (347 verifies) | 0.997 (0.962–1.036) |

The second extend boot repeats the first to the token (24 of 24 texts, 1,852 verifies), so the probe has no
boot-to-boot noise and the 0.9 % is the size of the effect on this prompt set: lower on 10 prompts, higher on 9,
equal on 5, against the pre-set floor of 0.95. The committed text follows the accept pattern (7 of 24 texts are the
same over 300 tokens between the two kernels), which is why a single greedy prompt moved by up to 0.47. At the
pooled ratio the throughput gain is 11–13 % from 7.3K on and about 1 % at 24 tokens. The 190K row is a second
session of the same three-boot shape on four documents of 190,026–190,032 tokens cut with the model's tokenizer
(`--doc-tokens`): the second extend boot again repeats the first to the token, and the split stage reads lower on
three documents and higher on one ([receipts](profiling/rad28-draft-window-serving-2026-11-10/accept-deep-compare.json)).

Quality on the split side: capabilities 5/5, greedy needle 9/9 to 197K
([receipt](quality/rad28-on1-natural-greedy.json)), and the forced greedy ladder starts with the extend side's text
at all four depths.

Disposition: adopted as patch 126. Code default off; the FP8 `qwen38` preset exports
`SGLANG_RDNA4_SPLITKV_WINDOW=1` with 16 splits (`SPLITKV_WINDOW=0` restores the extend kernel), read back from the
server environment and the active line on both ranks in the control's split boot. A kernel change on the
speculative path now takes the paired greedy accept probe next to the sampled ladder. The target verify is 40–49 ms
of the 51–60 ms DSpark cycle, 10–14 ms over a plain step; RAD-22b starts with a launch census of the verify pass.

The canonical sweep on the shipped preset with patches 125 and 126 (bare `scripts/launch.sh qwen38`, the same with
`QWEN38_SPEC=0`, and the DFlash2 comparison drafter), five runs per depth, tok/s at 24 / 7.3K / 58K / 197K input:

| arm | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DSpark (preset), median | 50.844 | 72.459 | 66.800 | 50.720 |
| DSpark, previous canonical row (patches 121–124) | 51.051 | 63.740 | 55.892 | 35.672 |
| no speculation, median | 34.264 | 33.560 | 32.115 | 28.681 |
| DSpark / no speculation | 1.48× | 2.16× | 2.08× | 1.77× |
| DFlash2 drafter, cold first run | 65.66 | 75.56 | 67.68 | 52.03 |
| DFlash2 drafter, median | 65.478 | 76.084 | 70.163 | 71.912 |

Both DSpark rows sit on the same 80 / 38 / 33 / 37-token continuations, so they compare kernels: +13.7 % / +19.5 % /
+42.2 % at 7.3K / 58K / 197K and −0.4 % at 24 tokens. The no-spec row repeats the previous one (34.270 / 33.615 /
32.129 / 28.715) within 0.2 %: the two patches are on the speculative path. The DFlash2 rate follows its
continuation: the 197K cold run decodes the 37-token continuation of the other two arms at 52.0 tok/s and the four
repeats decode a 46-token one at 71.5–72.1, and at 58K the cold run takes 46 tokens and the repeats 33. The gap table
against vllm-radiance uses the cold runs (radiance serves every request cold): 1.52 / 1.32 / 1.30 / 1.75× behind,
from 1.5–2.3×. Cold prefill at 7.3K / 58K / 197K: 2,334 / 1,782 / 1,070 tok/s without speculation, 2,277 / 1,745 /
1,052 on the DSpark server (187.6 s for the 197K prompt). Capabilities 5/5 on both speculative servers; the grouped
verify stage is active on both ranks of both, the windowed draft stage on DSpark only
([DSpark](qwen38-27b-fp8/decode-canonical-dspark-2026-11-10-94p.json),
[no-spec](qwen38-27b-fp8/decode-canonical-nospec-2026-11-10-94p.json),
[DFlash2](qwen38-27b-fp8/decode-canonical-dflash2-2026-11-10-94p.json)). These are the README and results.json rows.

### RAD-22b — verify launch census: the nine-row block-FP8 GEMM and its quantiser are about half of the verify's 10–14 ms over a plain step; no patch, kernel bench next as RAD-29 (2026-11-10)

Eager launch census (`scripts/bench/launch_census.py --span`) of the DSpark target verify (`step[VERIFY`) against
the no-spec decode step (`step[DECODE`) on the shipped FP8 `qwen38` preset (patches 121–126), one boot per arm with
`--disable-cuda-graph`, a short window (24 prompt tokens: 31 plain steps, 40 verifies) and a deep one (58,483
tokens: 31 plain steps, 10 verifies)
([diffs and censuses](profiling/rad22b-verify-census-2026-11-10/),
[no-spec windows](profiling/rad22b-verify-census-nospec-2026-11-10/)). Traced ms per pass per rank:

| family | launches, step → verify | 24 tokens | 58,483 tokens | what changes at nine rows |
|---|---:|---:|---:|---|
| block-FP8 linears | 256 → 256 | 20.27 → 24.97 (+4.70) | 20.35 → 26.43 (+6.08) | HIP W8A16 GEMV at 600 GB/s → Triton W8A8 tile at 487 / 460 GB/s |
| activation quantiser | 0 → 256 | +0.65 | +0.70 | one launch in front of every W8A8 tile |
| all-reduce | 130 → 130 | 9.70 → 16.90 (+7.20) | 9.55 → 18.10 (+8.55) | nine-row payloads; the per-launch minimum gives +1.25 / +1.74 |
| DeltaNet recurrence and conv | 97 → 96 | 0.44 → 1.75 (+1.30) | 0.46 → 1.84 (+1.37) | snapshotting recurrence, 48 launches of 29 µs |
| attention | 67 → 66 | 0.35 → 1.02 (+0.67) | 2.18 → 4.07 (+1.89) | grouped prefix stage 0.60 / 3.19 ms plus combine 0.29 / 0.67 against the decode kernel |
| copies, cat, compare | 188 → 410 | +0.76 | +0.83 | 177 small copies, 48 cat, 48 compare per verify |
| LM head | 1 → 1 | 2.34 → 2.63 (+0.29) | 2.27 → 2.55 (+0.28) | nine rows through rocBLAS |
| total traced | 1,061 → 1,538 | 34.81 → 55.14 | 36.57 → 56.53 | |

What the trace can carry. Launch counts are exact and a verify is one target forward: 256 linears, 130 reductions,
48 recurrence updates, 16 prefix stages and 16 combines, one LM head. Kernels of 20 µs and more trace at their
kernel-bench rates: the plain step's 256 GEMVs read 12.16 GB of weights per rank in 20.27 ms (600 GB/s, 640 GB/s
roofline). Three readings are not sizes. The all-reduce duration includes the wait for the peer rank (0.068 ms per
call on rank 0 against 0.187 on rank 1 in the same window), so its +7–8.5 ms is an upper reading and the
per-launch minimum a lower one. Host-timed asynchronous operations (an 8-byte device copy, the `argmax` memset)
include stream queue wait: one `_small_copy_kernel` reads 4.56 ms in the short verify and is left out of the
copies row, and the short-window draft annotation (59.2 ms on the GPU track against 7.7 ms on the CPU) overlaps
the following verify, so only the deep draft census is usable (261 launches, 4.0 ms traced, 6.5 ms span). The
census "floor" column pools every shape of a kernel name and is a weak lower bound.

Sized this way the rows sum to 9.8 ms at 24 tokens and 13.1 ms at 58K with the all-reduce at its lower reading,
against 10.8 and 11.8 ms between the graphed verify stage and a graphed plain step. The nine-row GEMM with its
quantiser is the largest family at both depths: 5.4 and 6.8 ms. The second receipt agrees: on the pre-split shapes
([libr4d bench](profiling/libr4d-kernel-bench/m16-dev0.json), 13.91 GiB per forward, cold rotation) the vendor's
WMMA tile holds its one-row rate at eight rows (25.1 ms per forward against 24.5 for its GEMV) where our Triton
tile reads 27.9 ms.

Disposition: census done, no patch. The verify's excess is spread over five kernel families; the eager host gap
(30 ms per verify against 14 per plain step) is not part of the graphed verify. RAD-29 takes the first family: a W8A16 GEMM for 2–32 rows that decodes E4M3 weights to bf16 in registers and feeds
`v_wmma_f32_16x16x16_bf16`, no activation quantiser and the checkpoint's row-major weights, the same numeric class
as the one-row decode GEMV. A scalar multi-row extension of the GEMV is closed on paper: nine rows need about 750
VALU cycles per 2 KiB of weights per wave, about 410 GB/s, below the Triton tile. The all-reduce at nine-row
payloads is ranked after a two-card kernel bench at that payload, the snapshotting recurrence (1.3 ms) and the
copies (0.8 ms) after that.

### RAD-15 — int8 LM head with a proven arg-max window: greedy no-spec decode +1.2–2.5 % with the control's text; patch 127, opt-in (2026-11-10)

Mechanism (patch 127, `SGLANG_RDNA4_INT8_LM_HEAD=1`). The one-row decode graph ends at the last hidden state and
the head runs eagerly after every replay. A greedy request with no logit processing (no logprobs, grammar, logit
bias, penalties or custom processors) goes through an int8 copy of the head, one scale per row per 128 columns: one
pass gives every vocabulary row an approximate logit and a proven half width, the rows that can still be the
arg-max are rescored on the bf16 weight, and the token is served only when the window fits 256 slots and best minus
second exceeds two bf16 steps over both ranks. Every other step, and every step the filter cannot prove, runs the
unchanged bf16 head on the stored hidden row. The served token is the bf16 head's arg-max either way. The filter
stays off under speculative decoding, batch-invariant mode, DP attention and a LoRA-wrapped or quantised head, and
logs the reason.

Kernel (`scripts/bench/bench_lm_head_int8_hip.py`,
[receipt](profiling/rad15-lm-head-kernel-2026-11-10/kernel-bench.json)), one card, one rank's shard of 124,160 ×
5,120, replayed over the 4,873 captured head inputs of the study: bf16 head 2,549 µs; filter 1,095 µs (int8 pass
and bound 1,072, norms 5.4, compaction 5.4, rescoring 8.0, reduction 3.5). 0 bound violations (largest use of the
bound 0.095), 0 window misses, window p50 1 / p99 18.5 / max 164 rows. With the two-step near-tie rule 95.4 % of
the steps are served by the filter, 223 fall back as near ties, 0 wrong tokens.

Serving A/B (`qwen38` FP8, no speculation, one session, boot order base → plumbing → int8 → int8 → plumbing →
base; the plumbing arm, `SGLANG_RDNA4_INT8_LM_HEAD_FULL=1`, keeps the deferral and runs the bf16 head on every
step; [receipts](profiling/rad15-lm-head-serving-2026-11-10/)). Canonical sweep at temperature 0, tok/s:

| arm | 24 | 7,331 | 58,483 | 197,326 input tokens |
|---|---:|---:|---:|---:|
| control, boots 1 / 6 | 34.54 / 34.26 | 33.66 / 33.61 | 32.10 / 32.18 | 28.93 / 28.72 |
| plumbing, boots 2 / 5 | 34.20 / 34.10 | 33.58 / 33.55 | 32.05 / 32.05 | 28.63 / 28.63 |
| int8 filter, boots 3 / 4 | 35.34 / 35.21 | 34.39 / 34.36 | 32.69 / 32.75 | 29.21 / 29.17 |
| int8 over control | ×1.025 | ×1.022 | ×1.018 | ×1.012 |
| plumbing over control | ×0.993 | ×0.998 | ×0.997 | ×0.993 |

Forced 200-token rows at 24 / 58,483 tokens, ms per token, mean of two boots: greedy 29.20 / 31.01 on the control,
29.29 / 31.20 on the plumbing arm, 28.55 / 30.33 with the filter (−0.66 / −0.69 ms); sampled at the model's
recommended settings (temperature 1.0, top-p 0.95, top-k 20) 29.57 / 31.50, 29.62 / 31.57 and 29.63 / 31.58, so a
sampled request pays the deferral (+0.06–0.08 ms) and gains nothing. The kernel saves 1.45 ms per step and the served step gains half of that: the
eager tail adds an all-gather of the per-rank result, a readback for the decision and a logit write (97 + 67 + 60
µs in the stage diagnostic, which waits for the device after every stage and is not a timing arm), the deferral
itself costs 0.09–0.19 ms, and one step in twenty runs both heads.

Counters over the two int8 boots: 4,096 deferred steps each; 2,469 and 2,741 served by the filter, 135 and 161
unproven (94.8 and 94.5 % of the eligible steps proven, the kernel bench's 95.4 % on other text), the rest
requested the bf16 head (sampling, logprobs, bias, schema). Identity: 56 greedy outputs of the four deferred-head
boots (six identity prompts and eight route cases per boot) against the control's, 0 diverge; the two controls
agree with each other. Greedy needle 9/9 at 32K / 131K / 197K on the int8 arm
([receipt](quality/rad15-fast1-natural-greedy.json)); capabilities 4/4 on control, plumbing and int8 (basic, tool
call, thinking, image; the video check was not run). Route probe (`scripts/eval/greedy_route_probe.py`: plain,
code, tool call, thinking + tool call, JSON schema, logprobs, logit bias, penalty, concurrent requests, sampled)
9/10 on every arm, the control included: the logit-bias case bans the five first tokens of the expected answer and
gets an empty answer from every server, so it cannot gate until it carries a positive-bias sub-case. Offline
preflight of the tail (`scripts/test/preflight_lm_head_int8_tail.py`) on one and two ranks at hidden sizes 512,
640 and 5,120: 0 wrong tokens, the fallback step counted on every rank.

Memory: the int8 copy is 0.63 GiB per card and counts as weight memory, so the KV pool shrinks from 735,510 to
692,246 tokens at the same `MEM`.

Disposition: adopted as patch 127, code default off, not in a preset. `INT8_LM_HEAD=1` on the launcher opts the
no-spec FP8 `qwen38` server in; it speeds up greedy requests only, and the model's recommended sampling runs the
bf16 head. A preset default waits for a sampling path (the study's proven top-20 window fits 1,024 rescored rows).
Radiance's head (0.47 ms) stays about 0.6 ms per step ahead of the filter kernel.

### RAD-29 — W8A16 WMMA GEMM for verify rows: DSpark cycle −6.5–7.9 % at every depth, canonical DSpark sweep +8–16 %; patch 128, qwen38 FP8 preset default (2026-11-10)

Mechanism (patch 128, `SGLANG_RDNA4_FP8_GEMM_BF16=1`, row cap `SGLANG_RDNA4_FP8_GEMM_BF16_MAX_M`). A dense
128 × 128 block-FP8 linear called with 2–32 bf16 rows (the speculative verify block, prompt tails) goes to a
native HIP kernel (`kernels/aot/csrc/quantization/fp8/fp8_gemm_bf16_hip.cu`, built by
`scripts/build_fp8_gemm_bf16.sh`) instead of the activation quantiser and the Triton W8A8 tile. A wave owns
sixteen weight rows: E4M3 bytes become bf16 in registers (exact, four significant bits), the bf16 activation is
the other `v_wmma_f32_16x16x16_bf16` operand, the weight is read row-major straight from the checkpoint layout,
and a 128-column block accumulates unscaled and folds its scale once. The WMMA lane map, the weight-as-A
arrangement and the per-block fold follow radiance's `r4d_fp8_wmma.h` and `r4d_gemm_fp8a8.hip` (Apache-2.0,
attribution in the source header); the bf16 activation path, the row-major read and the K split inside the
workgroup are local. One row stays on the patch-122 GEMV, more than 32 rows on the Triton tile.

Kernel (`scripts/bench/bench_fp8_gemm_bf16_hip.py`,
[receipts](profiling/rad29-gemm-bf16-kernel-2026-11-10/)), one idle card, the TP-split `qwen38` linears with their
launch counts summed per forward pass, 320 MB of rotating weight copies so the cache is cold, ms per forward per
rank:

| rows | 9 | 16 | 17 | 24 | 32 |
|---|---:|---:|---:|---:|---:|
| quantiser + Triton W8A8 tile | 24.11 | 24.43 | 33.72 | 34.52 | 34.56 |
| HIP W8A16 GEMM | 20.78 | 20.93 | 21.69 | 21.61 | 22.08 |
| one-row GEMV, same weights | 20.31 | 20.31 | 20.33 | 20.35 | 20.35 |

The GEMM stays within 2–9 % of the one-row rate up to 32 rows; the Triton tile pays a second 16-row tile from 17
rows on. Replayed from a captured graph the rows read 24.15 / 24.51 / 33.29 / 33.78 / 34.28 against 21.10 / 21.22
/ 22.03 / 21.93 / 22.37 ms. Check against an fp64 product on ragged shapes with asymmetric operands at 1 / 2 / 9
/ 16 / 17 / 32 rows and every K split: 702 of 702 cases inside the GEMV's tolerance, the E4M3 code table decodes
exactly. Against the product with unquantised activations (`mlp.gate_up_proj`, nine rows) the W8A8 path's largest
relative error is 3.1 % (cosine 0.99967) and the GEMM's 0.21 % (cosine 0.9999986). Hook preflight
(`scripts/test/preflight_fp8_gemm_bf16_hook.py`): seven linears at 2 / 9 / 16 / 17 / 32 rows through
`fp8_utils`, one extension call each with the switch on and none with it off, relative error 0.17 % on against
2.6 % off.

Serving A/B on the FP8 `qwen38` DSpark preset with patches 121–126 on both sides, one session, boot order control
→ GEMM → GEMM → control, then one no-spec boot per side
([receipts](profiling/rad29-gemm-bf16-serving-2026-11-10/)). Cycle time and accept length come from the server's
decode-batch lines; the sampled ladder is 400 tokens at T 1.0 / top-p 0.95 / top-k 20.

| by input tokens | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DSpark cycle, ms, sampled ladder, mean of two boots | 50.84 → 46.90 (−7.7 %) | 51.72 → 47.64 (−7.9 %) | 53.78 → 49.70 (−7.6 %) | 59.86 → 55.98 (−6.5 %) |
| the four boots, control / GEMM | 50.84, 50.84 / 46.91, 46.89 | 51.74, 51.69 / 47.71, 47.57 | 53.85, 53.71 / 49.71, 49.69 | 59.83, 59.89 / 56.04, 55.93 |
| DSpark cycle / plain step | 1.76 → 1.61 | 1.74 → 1.60 | 1.73 → 1.60 | 1.72 → 1.60 |
| canonical sweep, tok/s, two boots → two boots | 50.69 / 50.81 → 58.93 / 58.86 | 72.16 / 72.37 → 78.87 / 78.69 | 66.65 / 66.82 → 72.36 / 72.26 | 50.73 / 50.74 → 58.92 / 59.10 |
| sampled ladder, tok/s, mean of two boots | 51.3 → 56.2 | 51.6 → 54.9 | 47.6 → 49.6 | 37.3 → 40.5 |
| accept length, sampled, two boots → two boots | 2.60 / 2.60 → 2.44 / 2.58 | 2.62 / 2.50 → 2.58 / 2.51 | 2.48 / 2.44 → 2.51 / 2.38 | 2.42 / 2.00 → 1.85 / 2.35 |
| forced greedy ladder, one prompt: tok/s (accept) | 52.9 (2.67) → 57.4 (2.63) | 63.4 (3.00) → 62.9 (3.00) | 53.5 (2.80) → 61.5 (2.97) | 49.5 (3.00) → 44.0 (2.42) |
| no-spec canonical sweep, tok/s | 34.53 → 34.31 | 33.66 → 33.66 | 32.16 → 32.14 | 28.69 → 28.67 |

Every GEMM boot is shorter than every control boot at every depth; the canonical sweep has equal completion
tokens on both sides (80 / 38 / 33 / 37). The cycle saves 3.9–4.1 ms, the kernel bench predicts 3.3 ms per rank at
nine rows. A spec-arm rate follows its continuation: the single forced greedy prompt at 197K loses accept length
(3.00 → 2.42) and reads 11 % slower, while the paired probe at that depth does not move.

Accept length (`scripts/bench/spec_accept_probe.py`, 24 greedy prompts of 300 tokens, verify count per request):
3.787 → 3.769 pooled (×0.995, 95 % 0.972–1.019 over prompts) in the first order and 3.787 → 3.767 in the second;
the two control boots repeat to the token (24 of 24 texts). By group: 16 short prompts ×1.008, four documents of
190,000 characters ×1.011, four documents of 24,000 characters ×0.925 (all four lower, 95 % 0.908–0.961). The
verify now runs in the decode GEMV's numeric class, so the committed text differs from the control's on 22 of
24 prompts; the greedy sweep and the forced ladder start with the control's text at all four depths. No-spec:
greedy text identical on 6 of 6 probes, canonical rows within 0.7 % (one-row decode never reaches the kernel;
prompt tails of 2–32 rows do, first-token time 83 → 63 ms at 24 tokens and 118 → 145 ms at 7.3K on one boot per
side, not gated). Capabilities 5/5 on the GEMM arm (basic, tool call, thinking, image, video), greedy needle 9/9
at 32K / 131K / 197K ([receipt](quality/rad29-gemm1-natural-greedy.json), 33,904 / 137,094 / 208,296 actual
prompt tokens).

Disposition: adopted as patch 128, code default off, default on in the FP8 `qwen38` preset (`FP8_GEMM_BF16=0`
restores the quantiser and the Triton tile). The gate held as written: cycle shorter at all four depths in both
orders, pooled accept ×0.995 against a floor of 0.95, needle 9/9, capabilities 5/5, no no-spec row more than 2 %
below the control. The four-document group at 24,000 characters is below the floor on its own and too small to
read; a larger paired control at that size runs with the canonical sweep on the shipped preset. Other FP8 presets
keep the Triton tile until their own A/B. The cycle is 1.60 plain steps at every depth, against radiance's 1.3.

### RAD-25 — in-graph all-reduce on an uncached staging buffer: no-spec decode +1.8–2.1 % at every depth, DSpark cycle −1.0–1.1 %; patch 129, qwen38 FP8 preset default (2026-11-10)

Mechanism (patch 129 on top of patch 119; the server takes the path with `SGLANG_USE_1STAGE_ALLREDUCE=1` and no
`--disable-custom-all-reduce`). Upstream's one-stage HIP all-reduce is a pull design: each rank copies its input
into a staging buffer and the peer reads that buffer through an IPC mapping. RAD-2 measured wrong sums on this rig
and its isolation test put the fault in the buffer's memory class: out of the PyTorch pool the peer reads the
previous payload, allocated uncached and fine-grained the same kernel is exact. Patch 129 allocates the staging
buffer with `allocate_meta_buffer` (the class of the signal buffer) when the group is not fully XGMI-linked, and
`should_custom_ar` declines every input that does not fit it (16 MiB less one byte;
`SGLANG_RDNA4_CUSTOM_AR_MAX_BYTES` lowers the limit). Decode steps and verify blocks reduce on the kernel inside
the captured graph and prompt tails below the limit on the same kernel eager; prefill chunks stay on RCCL, so the
in-place IPC path behind RAD-2's memory exhaustion is never taken. Logged once per group: `[RDNA4] custom
all-reduce: uncached staging buffer on a PCIe-linked group, inputs above 16777215 bytes stay on RCCL`, next to
patch 119's `[AR] All-reduce call path: custom all-reduce (CustomAllreduce, group tp)`.

Kernel (`scripts/bench/allreduce_rows_ladder.py`, two bare ranks on the patched class,
[receipts](profiling/rad25-custom-ar-serving-2026-11-10/allreduce-rows-ladder.json)), hidden size 5,120, a captured
graph of 130 reductions with fp32 and bf16 alternating, µs per reduction:

| rows | 1 | 9 | 16 | 32 |
|---|---:|---:|---:|---:|
| RCCL | 17.78 | 29.53 | 38.85 | 61.22 |
| one-stage kernel, uncached staging buffer | 10.75 | 22.26 | 32.21 | 58.85 |

Eager at 1 / 4 / 8 / 15 MB the kernel reads 108.7 / 398.2 / 779.9 / 1,435.1 µs against RCCL's 127.9 / 412.4 /
801.3 / 1,509.9, so no size cap below the buffer is set. Every output is the exact sum on both ranks, eager and in
the graph, at every row count and both dtypes; an input of the buffer size is declined.

Serving A/B on the FP8 `qwen38` preset with patches 121–128 on both sides, one session
([receipts](profiling/rad25-custom-ar-serving-2026-11-10/)): four DSpark boots in the order RCCL → custom → custom
→ RCCL, then four boots without speculation in the order custom → RCCL → RCCL → custom. Cycle time and accept
length come from the server's decode-batch lines; the sampled ladder is 400 tokens at T 1.0 / top-p 0.95 / top-k
20.

| by input tokens | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| no-spec canonical sweep, tok/s, two boots → two boots | 34.32 / 34.30 → 34.98 / 34.98 (+1.9 %) | 33.65 / 33.65 → 34.34 / 34.37 (+2.1 %) | 32.14 / 32.14 → 32.77 / 32.73 (+1.9 %) | 28.67 / 28.71 → 29.21 / 29.20 (+1.8 %) |
| no-spec step, ms | 29.14 → 28.59 | 29.72 → 29.11 | 31.12 → 30.54 | 34.86 → 34.24 |
| no-spec first token, ms | 62.4 / 62.9 → 58.4 / 59.0 | 119.3 / 118.3 → 112.9 / 113.5 | 123.3 / 123.5 → 119.3 / 118.9 | 107.0 / 106.7 → 103.7 / 103.3 |
| DSpark cycle, ms, sampled ladder, mean of two boots | 46.92 → 46.43 (−1.0 %) | 47.59 → 47.06 (−1.1 %) | 49.75 → 49.27 (−1.0 %) | 56.01 → 55.45 (−1.0 %) |
| the four boots, RCCL / custom | 46.94, 46.90 / 46.44, 46.42 | 47.61, 47.57 / 47.01, 47.11 | 49.80, 49.70 / 49.27, 49.27 | 56.00, 56.02 / 55.41, 55.50 |
| DSpark canonical sweep, tok/s, two boots → two boots | 59.00 / 58.97 → 59.82 / 59.64 | 78.81 / 78.79 → 79.57 / 79.66 | 72.59 / 72.36 → 73.21 / 73.10 | 59.06 / 59.09 → 59.59 / 59.61 |
| forced greedy ladder, one prompt: tok/s (cycle ms) | 57.32 (46.38) → 57.93 (45.81) | 62.90 (46.96) → 63.59 (46.46) | 61.49 (49.10) → 62.12 (48.65) | 44.02 (55.37) → 44.48 (54.82) |
| sampled ladder, tok/s, mean of two boots | 59.4 → 58.5 | 56.0 → 59.6 | 52.1 → 51.0 | 42.4 → 45.8 |
| accept length, sampled, two boots → two boots | 2.77 / 2.75 → 2.65 / 2.70 | 2.70 / 2.62 → 2.85 / 2.55 | 2.50 / 2.52 → 2.65 / 2.47 | 2.29 / 2.35 → 2.47 / 2.66 |

Every custom boot is faster than every RCCL boot at every depth, with and without speculation. The plain step
loses 0.55–0.62 ms against 0.91 ms predicted from the one-row kernel cell over 129 reductions; the DSpark cycle
loses 0.48–0.56 ms. The driver's line for a pass was 1 %: the no-spec side passes, the DSpark side reads
`partial` (×0.990 / 0.989 / 0.990 / 0.990, 58K and 197K miss the line by 0.01–0.04 points). The sampled ladder's
rate follows its unpaired accept length; the greedy rows are the rate compare. The canonical DSpark sweep has
equal completion tokens on all four boots (80 / 38 / 33 / 37) and reads +1.3 / +1.0 / +0.9 / +0.9 %, the forced
ladder +1.0–1.1 % with the same text.

Quality. The kernel adds the same two operands, so numerics do not move. No-spec greedy text is identical on 6 of
6 probes in both pairs. With DSpark the paired probe (`scripts/bench/spec_accept_probe.py`, 24 greedy prompts of
300 tokens, verify count per request) returns the control's text on 24 of 24 prompts in both pairs with accept
length 3.767 → 3.769 and 3.767 → 3.767 (one verify of 1,902 fewer on the first custom boot; the two RCCL boots
repeat to the token), and the greedy sweep and the forced ladder start with the control's text at all four
depths. Capabilities 5/5 on the first custom boot (basic, tool call, thinking, image, video), greedy needle 9/9 at
32K / 131K / 197K ([receipt](quality/rad25-car1-natural-greedy.json), 33,904 / 137,094 / 208,296 actual prompt
tokens).

Memory. VRAM in use per card, boot against the end of the arm, each arm with a 197K prefill: 1,340–1,342 MiB of
growth on the DSpark boots that run the same phases (custom +1 / +2 MiB against its control) and 1,710–1,711 MiB
on all four no-spec boots; the first custom boot also ran capabilities and the needle and grew 1,398 / 1,394 MiB.
The growth RAD-2's arm died of does not occur. The custom path costs 0.4–0.5 % of the token pool, as in RAD-2:
430,725 → 428,579 tokens with DSpark and 735,510 → 732,790 without.

Disposition: adopted as patch 129. The code path still needs both switches; the FP8 `qwen38` preset drops
`--disable-custom-all-reduce` and exports `SGLANG_USE_1STAGE_ALLREDUCE=1` (`ENABLE_CUSTOM_ALL_REDUCE=0` restores
RCCL). The rule fixed before the run was: adopt when one side passes, the other is not slower, and quality and
memory hold. RAD-2's disposition stands for a tree without patch 129: the PyTorch-pool buffer returns wrong sums.
Every other preset stays on RCCL until its own A/B. This A/B did not serve DFlash2 or concurrent requests; the
canonical sweep on the shipped preset boots a DFlash2 RCCL control and runs the request matrix with its
three-concurrent-request case on every arm. In this session's rows no-spec decode is 1.01–1.04× below radiance's
35.4 / 35.0 / 33.7 / 30.4 tok/s.

### RAD-29b — verify-row GEMM on the shipped preset: accept length ×1.003 over 48 mid-depth documents against the restore knob, cycle −7–8 %; the preset default stays (2026-11-10)

RAD-29's A/B served the kernel from a development tree, and its four documents of 24,000 characters read ×0.925
on accept length: below the floor on their own, and too few to read. This control boots the shipped `qwen38`
preset from the live tree (96 patches, extension rebuilt and installed by `scripts/build_fp8_gemm_bf16.sh`, no
`PYTHONPATH`, launcher defaults) against `FP8_GEMM_BF16=0`. Both boots have the same request history: the sampled
400-token ladder, then 48 greedy documents of 300 tokens, 12 each cut at 12,000 / 24,000 / 48,000 / 96,000
characters ([receipts](profiling/rad29b-shipped-accept-2026-11-10/)). The knob-off boot logs no GEMM line and
reads `SGLANG_RDNA4_FP8_GEMM_BF16=0` in the server environment; the shipped boots log the kernel's active line
and import from `/data/sgl-v0522`; the hook preflight passes on the live tree with the installed extension.

| Documents | Prompt tokens | Accept length, knob off → shipped | Ratio (95 % over documents) | Lower / higher | Estimated decode tok/s | End-to-end s |
|---|---|---|---|---|---|---|
| 12 × 12,000 characters | 2,448–4,791 | 3.614 → 3.704 | ×1.025 (0.992–1.058) | 3 / 8 | 70.8 → 78.9 (×1.113) | 70.0 → 68.8 |
| 12 × 24,000 | 4,733–11,281 | 3.830 → 3.782 | ×0.987 (0.918–1.046) | 8 / 4 | 75.1 → 80.5 (×1.073) | 88.5 → 85.2 |
| 12 × 48,000 | 9,574–21,402 | 3.901 → 3.947 | ×1.012 (0.974–1.046) | 5 / 7 | 76.2 → 83.7 (×1.098) | 129.9 → 126.2 |
| 12 × 96,000 | 19,218–41,394 | 3.885 → 3.828 | ×0.986 (0.941–1.025) | 6 / 5 | 75.1 → 80.2 (×1.067) | 218.8 → 216.3 |
| all 48 | 2,448–41,394 | 3.803 → 3.813 | ×1.003 (0.978–1.025) | 22 / 24 | 74.2 → 80.8 (×1.088) | 507.4 → 496.6 |

The estimated decode rate is tokens over verify count times the arm's cycle at the request's depth; end-to-end
seconds include the prefill. Cycle on the sampled ladder at 24 / 7.3K / 58K / 197K input: 50.90 / 51.92 / 53.86 /
59.98 → 46.91 / 47.71 / 49.73 / 55.99 ms (×0.922 / 0.919 / 0.923 / 0.933), within 0.2 ms of the
development-tree A/B on both sides; on the probe's own decode batches 51.02 → 46.97 ms at 7.3K and 51.90 → 47.97
at 58K. The committed text equals the control's on 4 of 48 documents, so the two sides are paired by prompt, not
by continuation.

The 24,000-character group that read ×0.925 on four documents reads ×0.987 on twelve, with an interval that
spans 1; no size group is below the control's estimated rate (lowest ratio ×1.067).

A second shipped boot ran the probe without the sampled ladder ahead of it: 9 of 48 texts and 10 of 48 verify
counts repeat the first shipped boot's, pooled accept 3.813 → 3.887 (×1.019, 95 % 0.996–1.045). Both boots
prefill every document from token 0 in the same chunks with no cached tokens. One document has the same text on
both shipped boots with 86 and 84 verifies (87 on the knob-off boot, same text), so the accept pattern differs
between two boots of one engine even where the text does not. The control boots of RAD-29 and RAD-25, each
with the seeded sampled ladder ahead of the probe, repeated 24 of 24 texts. This pair differs in request
history and in boot seed (every boot draws its own `--random-seed`), so it does not say which one moved the
text, and it is not a noise floor for the compare above, whose two sides ran the same requests in the same
order. RAD-29c separates the two.

Disposition: the preset default stays. The gate was fixed before the run (pooled accept not below 0.95× of the
control's, or the estimated decode rate not below the control's; a size group more than 3 % below the control's
rate named): pooled ×1.003, every group's estimated rate above the control's, no group named. The README rows
change from the shipped-preset canonical sweep that follows patch 129.

### Canonical sweep with patches 121–129 in the preset: DSpark 59.6 / 79.8 / 73.1 / 59.5 tok/s, no speculation 35.0 / 34.3 / 32.7 / 29.2; the in-graph all-reduce holds behind DFlash2 (2026-11-10)

Shipped `qwen38` preset from the live tree (97 patches, launcher defaults), `decode_ab.py` with five runs of 80
tokens, EOS on, thinking off, four boots: DSpark (the preset), the DFlash2 comparison drafter on the preset's
in-graph all-reduce, the same on RCCL (`ENABLE_CUSTOM_ALL_REDUCE=0`), and `QWEN38_SPEC=0`.

| arm | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DSpark (preset), median | 59.628 | 79.822 | 73.089 | 59.471 |
| DSpark, previous canonical row (patches 121–126) | 50.844 | 72.459 | 66.800 | 50.720 |
| no speculation, median | 35.022 | 34.320 | 32.744 | 29.181 |
| no speculation, previous canonical row | 34.264 | 33.560 | 32.115 | 28.681 |
| DSpark / no speculation | 1.70× | 2.33× | 2.23× | 2.04× |
| DFlash2 drafter, in-graph all-reduce, median | 79.059 | 76.986 | 69.983 | 57.359 |
| DFlash2 drafter, RCCL, median | 78.103 | 76.050 | 69.460 | 56.871 |
| DFlash2 drafter, in-graph all-reduce, cold first run | 79.32 | 76.76 | 58.65 | 56.77 |
| completion tokens, DSpark | 80 | 38 | 33 | 37 |
| completion tokens, no speculation and both DFlash2 boots | 80 | 38 | 47, then 46 | 37 |

The DSpark row sits on the continuations of the previous one, so the two compare kernels: +17.3 % / +10.2 % /
+9.4 % / +17.3 % from the verify-row GEMM (patch 128) and the in-graph all-reduce (patch 129). The no-spec row gains
+2.2 % / +2.3 % / +2.0 % / +1.7 % from the all-reduce, inside what RAD-25's A/B read. Cold prefill at 7.3K / 58K /
197K is 2,334 / 1,785 / 1,072 tok/s without speculation and 2,279 / 1,748 / 1,056 on the DSpark server (186.8 s for
the 197K prompt), within 0.4 % of the previous sweep: neither patch is on the prefill path. Pools: 428,579 tokens
with DSpark, 732,790 without speculation.

The two DFlash2 boots are RAD-25's open control. They decode the same token counts on every run, and the in-graph
path reads ×1.012 / ×1.012 / ×1.008 / ×1.009 on the medians and ×1.010 / ×1.010 / ×1.013 / ×1.012 on the cold first
runs: the preset default holds behind either drafter. The route probe passes 10 of 10 on all four servers with
three concurrent requests among its cases, the second RAD-25 follow-up; the capability probe passes 5 of 5 on the
three speculative servers.

The DFlash2 rows do not size the two patches. Both boots decode the no-spec arm's token counts on every run, where
the previous sweep's repeats took 33 tokens at 58K and 46 at 197K, so only three cells have equal tokens across the
sweeps: +20.7 % at 24 tokens (65.5 → 79.1), +1.2 % at 7.3K (76.1 → 77.0) and +9.1 % on the 197K cold run (52.0 →
56.8). The sweep records no verify counts, so a cell cannot be split into cycle time and accept pattern; the DFlash2
lane gets its own A/B against `FP8_GEMM_BF16=0` with the sampled ladder and the paired accept probe (RAD-29d). A
cold first run that lands on the repeats' text is no slower than they are (76.76 against 76.99 at 7.3K, 56.77
against 57.36 at 197K); the 58K one decodes 47 tokens at 58.7 where the repeats decode 46 at 70.0.

Against vllm-radiance: no speculation 1.01 / 1.02 / 1.03 / 1.04× behind (from 1.03–1.06×). DFlash2 on the cold
first runs, which carry radiance's completion tokens (80 / 38 / 47 / 37): 1.26 / 1.30 / 1.50 / 1.60× behind. The
previous sweep read 1.52 / 1.32 / 1.30 / 1.75×, its 58K cell on a 46-token cold run against radiance's 47. Cold
prefill is 1.77 / 2.03 / 2.35× behind, unchanged.

Receipts: `qwen38-27b-fp8/{decode,capabilities,route}-canonical-<arm>-2026-11-10-97p.json` for `dspark`, `dflash2`,
`dflash2-rccl` and (decode, route) `nospec`, `prefill-canonical-{dspark,nospec}-2026-11-10-97p.json`. These are the
README and results.json rows.

### RAD-10 — cold prefill split from the server's chunk reports: the 197K prompt is 84 s depth-free and 100 s depth-bound, and the prefix attention runs 3× behind the rate radiance states for its kernel; no patch, kernel profile in RAD-10a (2026-11-10)

The scheduler logs one `Prefill batch` line per chunk whose `input throughput` is that batch's tokens over the
time since the previous report, so chunk *i* of a prompt took `new tokens / throughput` seconds on a prefix of
`cached + i × chunk` tokens. `scripts/bench/prefill_chunk_curve.py` reads those lines and fits chunk seconds =
intercept + slope × prefix depth per chunked prompt, without the first chunk (its interval holds the idle time
before the request) and the short last one. Input: the server logs of the canonical sweep above, so no profiler
and no GPU time.

| boot, chunk | prompt | s per chunk at depth 0 | + s per 1K of prefix | fit rms, s | depth-free, s | depth-bound, s | depth-bound share |
|---|---|---:|---:|---:|---:|---:|---:|
| no speculation, 8192 | 58,483 cold | 3.499 | 0.0433 | 0.006 | 25.0 | 7.8 | 23.8 % |
| | 197,326 cold | 3.481 | 0.0438 | 0.011 | 83.8 | 99.7 | 54.3 % |
| | 138,894 behind 58,432 cached | 3.419 | 0.0442 | 0.004 | 58.0 | 92.8 | 61.6 % |
| DSpark, 4096 | 58,483 cold | 1.746 | 0.0219 | 0.005 | 24.9 | 8.5 | 25.4 % |
| | 197,326 cold | 1.738 | 0.0220 | 0.008 | 83.7 | 102.6 | 55.1 % |
| | 138,894 behind 58,432 cached | 1.713 | 0.0222 | 0.008 | 58.1 | 94.7 | 62.0 % |

Each cold prompt ran twice and the second fit repeats the first within 0.6 %. The two parts sum to 183.6 s on the
197K no-spec prompt against the 184.1 s median of `prefill_ttft.py`. The depth-free cost is 0.425 ms per token at
either chunk size and the slope halves with the chunk, so 4096 against 8192 does not move the prefill rate: one
arm of RAD-20's chunk sweep is answered.

The slope is read as the 16 full-attention layers' loop over the prefix, the one stage whose work grows with
depth (DeltaNet carries a fixed-size state, the linears see the chunk's rows): 0.0438 s per 1K of prefix per
8192-token chunk is 2.74 ms per layer per 8.19 M (query, key) pairs, 2.99 G pairs/s per card at the rank's 12
query heads over 2 KV heads of dimension 256, with the fp8 QK dot of patch 108. The comment in radiance's
`r4d_attn_prefill_h256_gqa6.hip` states 22.7 ms with an fp8 cache for 2,048 queries at the end of 100K tokens
at the same per-rank geometry (`r4d_selftest --perfpaged`, not run here): 8.93 G pairs/s, 2.98× this tree's.

A second route to the same number uses totals only. T(N) = αN + γN² through the 58K and 197K medians gives
α = 0.4035 ms per token and γ = 2.68e-9 s per token² here (the 7.3K run sits 1.3 % above the model), and
α = 0.2243, γ = 8.75e-10 through radiance's 16.1 s and 78.3 s (RAD-0; its 7.3K run sits 4.8 % above). The
radiance pair is a model through two of its totals, not a measurement of its stages. γ is 3.07× apart, α 1.80×.

| cold prompt | gap to radiance, s | in the N² term | in the N term |
|---|---:|---:|---:|
| 58,483 | 16.7 | 6.2 | 10.5 |
| 197,326 | 105.8 | 70.4 | 35.4 |

Two thirds of the 197K gap is attention over the prefix; at 58K and below the depth-free stages lead (DeltaNet
chunk kernels, the block-FP8 GEMM at chunk rows, norms, all-reduce). Radiance's γ alone would take the 197K cold
prefill from 184.1 to 113.7 s (1,072 → 1,736 tok/s) and the 58K one from 32.8 to 26.6 s (1,785 → 2,199).

No patch. The curve cannot split the depth-free part by kernel and rests on the reading that the slope is
attention: RAD-10a (below) profiles a cold prefill at 7.3K / 58K / 197K with the profiler's Python stacks off
and a memory guard, confirms the reading and orders the ports. The DFlash2 boot's log holds two chunked prompts
whose last fitted chunk reads short (rms 1.27 s on one), so that boot has no receipt.

Receipts: `profiling/prefill-chunk-curve-2026-11-10/{nospec,dspark}.json`; unit test
`scripts/test/test_prefill_chunk_curve.py`.

### RAD-29c — greedy speculative output repeats to the token across boots on equal request history; the sampled ladder ahead of the probe moves it, the boot seed does not (2026-11-10)

RAD-29b's two shipped boots repeated 9 of 48 greedy texts. They differed in request history (one ran the seeded
sampled ladder ahead of the probe) and in boot seed (every boot draws its own `--random-seed`). Six boots of the
live tree (97 patches, `qwen38` DSpark preset, launcher defaults) run RAD-29b's probe with its arguments: 48
documents at temperature 0, 300 tokens each, 12 each cut at 12,000 / 24,000 / 48,000 / 96,000 characters
(2,448–41,394 prompt tokens, `scripts/bench/spec_accept_probe.py`;
[receipts](profiling/rad29c-greedy-repeat-2026-11-10/)). `rl` boots with `ENABLE_CUSTOM_ALL_REDUCE=0` and runs the
ladder, then the probe: the engine and the request order of RAD-29b's first shipped boot (`ship1`). `dl` is the
shipped default in the same order. `d1` / `d2` run the probe alone on drawn boot seeds, `s1` / `s2` the probe
alone with `--random-seed 7`. Every boot answers one fixed 17-token request first. A pair repeats when all 48
texts and all 48 verify counts are equal.

| Pair | What differs between the two boots | Same text | Same verify count | Accept length | Ratio (95 % over documents) |
|---|---|---|---|---|---|
| RAD-29b `ship1` / `rl` | boot seed | 48 / 48 | 48 / 48 | 3.813 → 3.813 | ×1.000 |
| `d1` / `d2` | boot seed | 48 / 48 | 48 / 48 | 3.887 → 3.887 | ×1.000 |
| `s1` / `s2` | nothing | 48 / 48 | 48 / 48 | 3.887 → 3.887 | ×1.000 |
| `d1` / `s1` | drawn boot seed against 7 | 48 / 48 | 48 / 48 | 3.887 → 3.887 | ×1.000 |
| `rl` / `dl` | RCCL against the in-graph all-reduce (patch 129), boot seed | 48 / 48 | 48 / 48 | 3.813 → 3.813 | ×1.000 |
| RAD-29b `ship2` / `d1` | the same, without the ladder | 48 / 48 | 48 / 48 | 3.887 → 3.887 | ×1.000 |
| `d1` / `dl` | the sampled ladder ahead of the probe, boot seed | 9 / 48 | 10 / 48 | 3.887 → 3.813 | ×0.981 (0.958–1.002) |

Every pair on equal request history repeats to the token: on drawn boot seeds, on a fixed one, and across the two
all-reduce paths. The boot seed does not reach a temperature-0 request. The one pair that mixes histories is the
one that differs: 9 of 48 texts, 10 of 48 verify counts, pooled accept ×0.981, by size group ×0.998 / 0.962 /
0.962 / 1.001. Prompt tokens are equal on all 48 documents and completion tokens on 47. Six documents commit the
same text on both boots with different verify counts (84 against 86 on one), so the drafts differ where the text
does not.

The ladder's own sampled text is not what carries over. Its first answer at 24 input tokens opens "# The
Bottleneck of Silicon" on `ship1`, "# The Engine of Compute" on `rl` and "# The Engine of Modern Computing" on
`dl`, at equal prompts and forced completion lengths (two 400-token runs at each of four depths), and the probe
behind it is the same to the token on all three boots. The state the ladder leaves therefore follows its prompts
and token counts. Which state it is (pool layout, cached prompts, drafter buffers) is not measured; the gate asked
for it only on the outcomes where boots do not repeat.

Patch 129 at equal history (`rl` / `dl`): 48 of 48 texts and verify counts, accept ×1.000 against a floor of 0.95,
cycle on the sampled ladder 46.95 / 47.73 / 49.81 / 56.00 → 46.51 / 47.10 / 49.29 / 55.54 ms at 24 / 7.3K / 58K /
197K input (×0.991 / 0.987 / 0.990 / 0.992, one boot per side). The in-graph all-reduce leaves greedy speculative
output unchanged.

Disposition, by the gate fixed before the run (`ladder-repeat:bare-repeat:seed-repeat`): a boot repeats given its
history, so a paired greedy accept probe runs the same requests in the same order on both sides, and one boot per
side is then enough: two boots of one engine differ by nothing. A pair that mixes histories reads ×0.981 pooled and
×0.962 in a size group with no engine change; RAD-29b's ×1.019 between its two shipped boots is this pair read the
other way. RAD-28's and RAD-29b's compares ran both sides in one request order. RAD-29's and RAD-25's first
pairs ran capabilities ahead of the treatment boot only; their second pairs ran one order on both sides and read
the same (RAD-29 ×0.995 on both pairs; RAD-25 ×1.0005 and ×1.000, 24 of 24 texts on both), so those
dispositions stand. Those receipts size two smaller history differences: RAD-25's `car1` (capabilities and the
temperature-0 ladder ahead) against `car2` (neither) commits 24 of 24 equal texts at accept 3.7685 against
3.7666, and its `rccl1` against `rccl2`, which differ in the temperature-0 ladder alone, repeat exactly.
RAD-29d and FLINT-4b run every drafter boot through one request order; RAD-29d's fixed boot seed is not needed
for the greedy probe.

### RAD-10a — cold prefill by kernel, serially attributed: at 197K the attention over the prefix is 57 %, the all-reduce 20 % and the block-FP8 GEMM 17 %; at 7.3K the all-reduce leads with 43 %; the summed-duration table names copies, an artifact (2026-11-10)

One no-speculation boot of the shipped qwen38 preset (97 patches, seed 7, capabilities 5/5, gate `ok`). Unprofiled
cold prefill first (`prefill_ttft.py`, three cold runs per depth), then one profiler window per depth around a
cold `max_tokens=1` request (Python stacks off, one trace per rank).

| prompt tokens | cold prefill, s | tok/s | profiled wall, s | over unprofiled |
|---:|---:|---:|---:|---:|
| 7,331 | 3.129 | 2,343 | 3.155 | ×1.01 |
| 58,483 | 32.793 | 1,783 | 32.771 | ×1.00 |
| 197,326 | 184.436 | 1,070 | 184.087 | ×1.00 |

The chunk curve of this boot repeats RAD-10 on three 197K runs: 3.477 / 3.477 / 3.511 s per 8192-token chunk
plus 0.04384 / 0.04380 / 0.04375 s per 1K of prefix, 83.8 s depth-free and 99.9 s depth-bound (54.4 %).

**The summed table is an artifact.** `prefill_profile_summary.py` sums recorded kernel durations per family and
reads "copies / casts / elementwise" at 46 to 51 % with the cards "busy 197 %". Per rank the recorded durations
sum to ×2.10 / ×2.79 / ×2.92 of the trace span at 7.3K / 58K / 197K, while the union of the recorded intervals
equals the span (×1.000): the device queue is busy for the whole wall and never twice at once. The excess sits in
a few events recorded as open across the kernels that follow them; at 197K, 225 `Memcpy HtoD` events record 173 s
and 1,600 FP32→BF16 cast events record 177 s per rank, and three events are open for 92.5 % of the span.
`scripts/bench/trace_serial_attribution.py` charges every instant of the union to the open event that ends
first, the one the queue is running. The attention, the GEMM and the DeltaNet kernels keep their recorded time
under that rule (the attention reads 104.38 s both ways); the copies fall from 351.6 to 2.2 s and the all-reduce
from 39.9 to 36.5 s, one of its events being recorded at 3.3 s. Rank 0, rank 1 within 0.1 s:

| prompt (span) | extend attention | all-reduce | block-FP8 GEMM | DeltaNet chunk | norm / quantiser | copies / casts | MLP activation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7,331 (3.155 s) | 0.12 s, 3.8 % | 1.35 s, 42.9 % | 1.19 s, 37.7 % | 0.16 s, 5.1 % | 0.13 s, 4.2 % | 0.14 s, 4.5 % | 0.04 s, 1.3 % |
| 58,483 (32.76 s) | 9.08 s, 27.7 % | 10.79 s, 32.9 % | 9.43 s, 28.8 % | 1.28 s, 3.9 % | 1.07 s, 3.3 % | 0.68 s, 2.1 % | 0.32 s, 1.0 % |
| 197,326 (184.07 s) | 104.38 s, 56.7 % | 36.53 s, 19.8 % | 31.50 s, 17.1 % | 4.36 s, 2.4 % | 3.61 s, 2.0 % | 2.22 s, 1.2 % | 1.07 s, 0.6 % |

Launches per rank at 197K: 400 attention (one per full-attention layer per chunk, 0.26 s each), 3,250 all-reduce
(3,121 RCCL, 129 small ones on the custom path), 6,400 GEMM (4.9 ms each), 12,000 DeltaNet chunk kernels.

**Depth split.** RAD-10's reading holds: the slope is the attention. Its 104.4 s are the 99.9 s depth-bound part
plus about 4 s over the chunk's own keys (0.119 s at 7.3K scales to 0.15 s per full chunk). The depth-free 83.8 s
are all-reduce 36.5, GEMM 31.5, attention inside the chunk 4, DeltaNet kernels 4.4, norms and quantisers 3.6,
copies 2.2 and the activation 1.1 s. RAD-10 listed the DeltaNet chunk kernels first among the depth-free stages;
they are 2.4 to 5.1 %, and the all-reduce and the GEMM carry four fifths of that part.

**The all-reduce is bound by the link and half of its calls carry FP32.** A full chunk shows two call sizes:
1,559 calls near 7.95 ms and 1,535 between 15 and 21 ms (64 near 7.05 ms and 64 near 13.98 ms at 7,331 rows).
The MLP sum of 8,192 rows × 5,120 is 83.9 MB in BF16; the attention and DeltaNet-mixer sums take the HIP FP32
path of `layer_boundary/ops.attn_tp_all_reduce` (cast to FP32, sum, cast back) and are 167.8 MB. Both sizes move
at 10.6 to 10.8 GB/s per direction, the 10.68 GB/s RCCL sustains on this box from 4 to 512 MB (PCIe peer-to-peer
transport, above). By bytes: 197,326 rows × 5,120 × (2 + 4) B × 64 layers = 388 GB, 36.3 s at that rate against
36.5 s measured. BF16 on both sums would be 259 GB, 24.2 s. On two ranks the FP32 sum of two BF16 values rounded
back to BF16 is the correctly rounded BF16 sum, so the wider wire should buy nothing there; that is an argument,
not a measurement, and RAD-30 measures it (equality on a two-rank kernel bench, then a serving A/B). Radiance
serves this model on the exact BF16 wire and overlaps the trunk's reductions with the other slice's compute
(`docs/ARCHITECTURES.md`, "Prefill overlap").

**Order of the prefill ports.** (1) The prefix attention, 57 % at 197K and 28 % at 58K: RAD-10b times radiance's
kernel on equal operands. (2) The all-reduce bytes, 20 to 43 %: RAD-30, expected −12.1 s at 197K (−6.6 %),
−3.6 s at 58K (−11 %) and −0.45 s at 7.3K (−14 %) if the sum is unchanged. (3) The block-FP8 GEMM at chunk rows,
17 to 38 %: RAD-20 (libr4d's tiled prefill GEMM read 1.45× in the sandbox, RAD-13). (4) Reductions beside
compute, after (2). The DeltaNet chunk kernels (RAD-19's conv block among them) and the norms are 2 to 5 % each
and are not targets. Against radiance's 78.3 s at 197K the 106 s gap is of the size of the attention alone.

No patch. Receipts: `profiling/rad10a-prefill-profile-2026-11-10/` (`prefill.json`, `curve.json`,
`profile-d*.json`, `summary.json` with the summed table, `serial-d*.json` with the serial one); reader
`scripts/bench/trace_serial_attribution.py`, unit test `scripts/test/test_trace_serial_attribution.py`.

### RAD-29d — the verify-row GEMM behind DFlash2: cycle −7.6–9.2 % at every depth, greedy accept length ×0.999 over 48 documents, the cycle is 1.46–1.52× a plain step; the preset default stays for the lane (2026-11-11)

Patch 128 was adopted on DSpark readings (RAD-29, RAD-29b). The canonical sweep with patches 121–129 moved the
DFlash2 rows by +20.7 % at 24 tokens and +1.2 % at 7.3K and records no verify counts, so the lane had neither a
cycle nor an accept reading of its own. Five boots of the live tree (97 patches, `qwen38` FP8, `QWEN38_SPEC=0`,
every boot `--random-seed 7`) in the order shipped, `FP8_GEMM_BF16=0`, no drafter, `FP8_GEMM_BF16=0`, shipped;
the four drafter boots load DFlash2. Every drafter boot runs one request order: a fixed short request,
capabilities, the seeded sampled ladder (two forced 400-token runs at 24 / 7,331 / 58,483 / 197,326 input
tokens), RAD-29c's 48-document greedy accept probe, the canonical five-run rows, then the canonical prompts
through `scripts/bench/spec_decode_rows.py`, which pairs a streamed rate with the verify count of an unstreamed
repeat ([receipts](profiling/rad29d-dflash2-lane-2026-11-11/)). Both shipped boots log the GEMM's active line and
the knob-off boots none; capabilities 5/5 on all five boots.

| Input tokens | Cycle, knob off (two boots), ms | Cycle, shipped (two boots), ms | Ratio | Plain step, ms | Shipped cycle over a plain step | Knob off |
|---|---|---|---|---|---|---|
| 24 | 46.56 / 46.48 | 42.33 / 42.34 | ×0.910 | 28.98 | ×1.461 | ×1.605 |
| 7,331 | 48.54 / 48.52 | 44.06 / 44.03 | ×0.908 | 29.56 | ×1.490 | ×1.642 |
| 58,483 | 50.65 / 50.67 | 46.29 / 46.34 | ×0.914 | 30.94 | ×1.497 | ×1.637 |
| 197,326 | 56.79 / 56.79 | 52.42 / 52.49 | ×0.924 | 34.61 | ×1.516 | ×1.641 |

The cycle is read from the server's decode-batch lines on the sampled ladder; the plain step is the no-drafter
boot's rate on the same ladder. Two boots of a side agree within 0.08 ms. On the accept probe's own decode
batches the cycle reads 48.13 → 43.66 ms at 7.3K and 49.14 → 44.78 at 58K.

Accept length over the 48 greedy documents (2,448–41,394 prompt tokens, 300 tokens each, no empty text): 3.636
with the knob off, 3.634 shipped, ×0.999 (95 % over documents 0.975–1.023), by size group ×0.989 / 1.010 /
0.985 / 1.014. Each side's two boots repeat 48 of 48 texts and verify counts, so both pairs read the same
numbers; between the sides 6 of 48 texts and 4 of 48 verify counts repeat, which pairs them by prompt and not by
continuation. Estimated decode rate on the documents (tokens over verifies times the side's cycle at depth)
75.2 → 82.7 tok/s (×1.100, groups ×1.091 / 1.114 / 1.085 / 1.113).

The canonical rows are one prompt per depth and 9 to 26 verifies per answer:

| Input tokens | Knob off: tokens / verifies / tok/s | Shipped: tokens / verifies / tok/s | Reading |
|---|---|---|---|
| 24 | 80 / 26 / 66.0 | 80 / 24 / 79.0 | equal token counts, ×1.196: the cycle (×0.906) and two verifies fewer |
| 7,331 | 38 / 10 / 77.0 | 38 / 11 / 77.1 | equal token counts, ×1.001: the shorter cycle pays for one more verify |
| 58,483 | 33 / 9 / 70.8 | 46 / 14 / 70.2 | different answers |
| 197,326 | 46 / 11 / 72.6 | 37 / 12 / 57.4 | different answers |

So the sweep's +20.7 % at 24 tokens is 10 points of cycle and the rest one answer's verify count, and its +1.2 %
at 7.3K hides the same cycle gain behind one more verify. At 197K the knob-off side commits a nine-token-longer
answer at 4.18 tokens per verify against 3.08, and its cell reads 72.6 tok/s against 57.4 with a cycle that is
3.9 ms longer. The no-drafter boot's answer has the shipped side's token count at 197K (37) and the knob-off
side's at 58K (33): neither side is the reference continuation. A speculative canonical cell moves by a quarter
on one answer's accept pattern, which is why the lane is sized by cycle and by the 48-document probe.

Disposition, by the gate fixed before the run (`keep`): the cycle is shorter on every shipped boot than on every
knob-off boot at every depth, pooled accept is ×0.999 against a floor of 0.95, and the estimated decode rate is
above the control's in every size group. The preset default stays for the DFlash2 lane and the launcher is
unchanged. The DFlash2 cycle of this tree is 1.46–1.52× the plain step of the same session against 1.60–1.64×
without the kernel and the 1.3× radiance states: 4.7 / 5.6 / 6.1 / 7.5 ms per cycle remain at the four depths.

### RAD-10b — the prefix attention on equal operands: the served extend kernel takes 3.5× the time of radiance's fp8-QK row at depth and is less exact than it; verdict `port` on both cards (2026-11-11)

RAD-10a put 104 s of the 184 s cold prefill at 197K into the attention over the prefix. `scripts/bench/bench_prefill_attention.py`
times that launch alone, inside the libr4d sandbox, on the operands of one full-attention layer of the `qwen38`
preset per rank (12 query heads over 2 KV heads, head size 256, fp8 e4m3 KV cache, causal, the last 8192 / 4096 /
2048 queries of a prompt of 8K to 197K tokens), the same data for every arm. This tree's arms call
`extend_attention_fwd` with the argument list of `TritonAttnBackend.forward_extend`: the served preset (fp8 QK,
patch 108) and the QK switch off. The vendor arms are the four paged rows of `attn_prefill_h256_gqa6_fp8kv`: exact
legs, fp8 QK (`qk8`), fp8 PV (`pv8`) and both. Each arm is compared with an fp64 reference on 48 sampled rows
before its time counts; times are medians over forward and reverse order on rotated copies of the cache. Card 0
ran every case and card 1 the two deep ones ([receipts](profiling/rad10b-prefill-attention-v2-2026-11-11/); the
[first run](profiling/rad10b-prefill-attention-2026-11-11/) measured the same times within 1.6 % and was
unreadable on three defects of the bench, listed below). No flag, every row valid.

8192 queries, card 0, ms per launch:

| Keys | Served (fp8 QK) | QK switch off | Vendor exact | Vendor qk8 | Vendor pv8 | Vendor qk8pv8 | Served over qk8 | over exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 9.04 | 7.68 | 5.85 | 3.78 | 5.48 | 2.97 | ×2.39 | ×1.54 |
| 65,536 | 163.3 | 334.1 | 76.5 | 47.2 | 71.6 | 37.1 | ×3.46 | ×2.13 |
| 131,072 | 342.7 | 733.1 | 157.8 | 96.9 | 147.9 | 76.1 | ×3.53 | ×2.17 |
| 196,608 | 521.1 | 1,143.6 | 238.4 | 146.6 | 224.0 | 114.6 | ×3.56 | ×2.19 |

Card 1 reads ×3.52 and ×3.55 over qk8 at 131,072 and 196,608 keys; 4096 queries read ×3.48 / ×3.59 at 65,536 /
196,608 keys and 2048 queries ×3.47 at 100,000. Linear fits at 8192 queries: served 8.35 ms + 2.720 ms per 1K
of prefix (3.01 G query-key pairs/s on the slope), vendor exact 5.85 + 1.235 (6.6 G), vendor qk8 3.78 + 0.758
(10.8 G), vendor qk8pv8 3.05 + 0.593 (13.8 G). The bench's slope times 16 layers is 0.0435 s per chunk per 1K of
prefix against the 0.0438 the server reports (×0.994), so the launch is the serving cost. The vendor's exact row
takes 30.7 ms at the shape for which its source states 22.7 ms (×1.35): the stated rate is not reached on this
rig, and every ratio here uses measured times.

Accuracy against the fp64 reference at 196,608 keys, lowest / mean cosine over the sampled rows:

| Arm | Lowest | Mean |
|---|---:|---:|
| Served (fp8 QK, e4m3 softmax weights) | 0.9917 | 0.9980 |
| QK switch off (e4m3 softmax weights) | 0.9917 | 0.9988 |
| Vendor exact | 0.999998 | 0.999998 |
| Vendor qk8 | 0.9985 | 0.9992 |
| Vendor pv8 | 0.9919 | 0.9995 |
| Vendor qk8pv8 | 0.9911 | 0.9988 |

On gfx1201 the prefix stage of the served kernel casts the softmax weights to e4m3 for the PV product without a
lift (the lifted branch is gated to another card), so with the QK switch off it is the class of the vendor's
`pv8` row and as served the class of `qk8pv8`. An fp64 model of that arithmetic (tile-wise running maximum, e4m3
weights in the numerator, exact weights in the denominator) agrees with the kernel to 0.999996 lowest cosine in
every deep case, so the loss is the arithmetic and not a defect. The synthetic logits are flat, which is the
worst case for a weight cast; the needle grid passes 9/9 on real prompts. Against the row of its own class the
served kernel takes ×4.4 to ×4.6, and the vendor's `qk8` row is both ×3.5 faster and more exact (RAD-31 holds the
lift for the verify stage).

Projected on the 197K cold prompt (24 chunks, 16 full-attention layers): 101.6 s of prefix attention per rank
with the served kernel, 46.9 s with the vendor's exact legs, 28.9 s with `qk8`, 22.6 s with `qk8pv8`. A port at
the `qk8` time takes 72.7 s off the 184.4 s cold prefill (1,070 → about 1,770 tok/s) and the 2.35× gap to
radiance at that depth to about 1.4×.

The first run's defects, fixed before this one: the floors (0.9999 / 0.995) were set for bf16 PV and failed the
e4m3-weight class at depth; the pairing called the served kernel `qk8`-class and the switch-off kernel exact;
the vendor arms did not hold their output buffer, so a later arm's stored output was overwritten by an earlier
arm's timed launches (cross-arm agreement near zero cosine in four of seven cases). The bench now carries a class
model per arm, holds every buffer it hands out and checksums stored outputs around the timed passes.

Disposition, by the gate fixed before the run (`port` on both cards: served time at least 1.5× the faster valid
row of `qk8` / exact at 8192 queries behind 123K and 188K of prefix, the row at least as exact as the served one):
a native HIP prefix-attention stage ported from the Apache-2.0 radiance tree (`libr4d/r4d_attn_prefill_h256_gqa6.hip`)
as a numbered patch with attribution, behind a switch, kernel bench on this bench's operands first, then a serving
A/B (RAD-10c). No tile sweep of the Triton kernel: the gap is 3.5×, not a tile choice.

### RAD-30 phase 0 — on two ranks the BF16 wire returns the bits of the FP32 detour for every pair of BF16 values, through RCCL and the custom path; the detour costs 8.6 ms per reduction at prefill size (2026-11-11)

On HIP the attention and DeltaNet-mixer sums of the `qwen38` preset cast to FP32, reduce and cast back
(`layer_boundary/ops.attn_tp_all_reduce`). With two addends the FP32 sum rounded back to BF16 is the correctly
rounded BF16 sum, so on two ranks a BF16 adder that rounds to nearest even returns the same bits.
`scripts/bench/allreduce_wire_equality.py` tests that on two bare ranks, no server: each rank holds one operand
of a pair of BF16 bit patterns and compares the BF16 all-reduce, the detour through the same transport and the
FP32 sum formed on the rank ([receipt](profiling/rad30-wire-equality-2026-11-11/allreduce-wire-equality.json),
gate `identical`, preflight 24 checks).

| Transport, call | Rows | Pairs per rank | Unequal |
|---|---:|---:|---:|
| RCCL outside a graph (the prefill call) | 8,192 | 4.32 G, every pair of bit patterns | 0 |
| RCCL inside a graph | 32 | 4.30 G, every pair | 0 |
| Custom path inside a graph | 32 | 4.30 G, every pair | 0 |
| Both, inside a graph | 1 / 9 / 16 | 8.0 M / 71.9 M / 127.8 M | 0 |
| Both, outside a graph | 1 to 1,024; RCCL also 2,048 | 0.12 M to 251.7 M | 0 |

9.28 G pairs through RCCL and 4.71 G through the custom path per rank, no unequal pattern on either rank, the FP32
wire equal to the local FP32 sum everywhere. 215.5 M results are NaN in both forms with different payload bits
(a NaN operand, or infinities of opposite sign), counted aside. The custom path takes BF16 up to 1,638 rows and
FP32 up to 819, so at 1,024 rows its BF16 sum was compared with the local sum alone, and at 2,048 rows it
declines both forms and serving uses RCCL.

Time of the two forms, both ranks alike:

| Call | BF16 wire | FP32 detour |
|---|---:|---:|
| RCCL, 8,192 × 5,120 | 7.83 ms | 16.40 ms |
| Custom path in a graph, 1 / 9 / 16 rows | 9.6 / 18.4 / 24.3 µs | 16.4 / 31.9 / 44.3 µs |
| RCCL in a graph, 1 / 9 / 16 rows | 18.0 / 25.2 / 32.7 µs | 23.7 / 39.2 / 52.1 µs |

A layer has one such sum, 64 per chunk or step. At 8.56 ms each the detour is 13.2 s of the 184.4 s cold prefill
at 197K, 3.9 s of the 32.8 s at 58K and about 0.5 s of the 3.1 s at 7.3K; in decode it is 0.43 ms of a plain step
and 0.87 ms of a 9-row verify.

Disposition, by the gate fixed before the run (`identical`): phase 1, a serving A/B of one switch that keeps the
attention-TP sum in BF16 on a two-rank group, from a development tree; greedy output is required to be equal to
the token, since no bit changes.

### RAD-30 phase 1 — the BF16 wire in serving: greedy output equal to the token on every comparison, cold prefill ×0.84 / ×0.88 / ×0.93 at 7.3K / 58K / 197K, no-spec decode +1.2–1.7 %, DSpark cycle ×0.98 (2026-11-11)

Eight boots of the `qwen38` FP8 preset from a development tree (the live tree plus one edit in
`layer_boundary/ops.py`), every boot `--random-seed 7`: no-spec control / wire / wire / control, then DSpark in the
same order. The switch `SGLANG_HIP_BF16_ATTN_SUM=1` keeps the attention-TP sum in BF16 when the group has two
ranks; the server logs the route once and the driver checks that line on every boot
([receipts](profiling/rad30-bf16-wire-serving-2026-11-11/), final line
`identity-identical:prefill-pass:nospec-faster:dspark-faster:needle-9of9:memory-ok`).

Identity, greedy, wire against control in both boot pairs, and the two controls and the two wire boots against
each other: canonical sweep 4/4 texts, forced 400-token ladder 4/4, six prompts at short depth 6/6, six at 196K
6/6, the 48 documents of the paired accept probe 48/48 with 14,303 tokens over 3,680 verifies on all four DSpark
boots. No token differs anywhere, as phase 0 requires.

| Cold prefill, mean of two boots | 7,331 tokens | 58,483 tokens | 197,326 tokens |
|---|---:|---:|---:|
| No-spec, FP32 detour | 3.128 s | 32.795 s | 184.088 s |
| No-spec, BF16 wire | 2.639 s (×0.844) | 28.747 s (×0.877) | 170.981 s (×0.929) |
| DSpark boots, FP32 detour | 3.314 s | 33.443 s | 186.674 s |
| DSpark boots, BF16 wire | 2.823 s (×0.852) | 29.420 s (×0.880) | 173.506 s (×0.930) |

The wire takes 0.49 / 4.05 / 13.1 s off the prefill; phase 0 put the detour at 0.5 / 3.9 / 13.2 s. Every wire boot
is faster than every control boot at every depth.

| Decode, mean of two boots | 24 | 7.3K | 58K | 197K |
|---|---:|---:|---:|---:|
| No-spec canonical, FP32 detour, tok/s | 34.99 | 34.34 | 32.76 | 29.29 |
| No-spec canonical, BF16 wire, tok/s | 35.57 (×1.017) | 34.87 (×1.016) | 33.29 (×1.016) | 29.63 (×1.012) |
| No-spec forced 400 tokens, wire over detour | ×1.012 | ×1.012 | ×1.015 | ×1.014 |
| DSpark cycle, FP32 detour, ms | 46.42 | 47.10 | 49.24 | 55.56 |
| DSpark cycle, BF16 wire, ms | 45.49 (×0.980) | 46.15 (×0.980) | 48.13 (×0.978) | 54.60 (×0.983) |

Accept length is equal on the four DSpark boots at every depth (2.66 / 2.44 / 2.44 / 2.37 on the sampled ladder,
3.887 on the greedy probe), so the cycle time carries the whole DSpark gain. Needle 9/9 on a wire boot,
capabilities 5/5 on all eight boots, VRAM at the end of an arm 137–158 MiB per card lower without speculation and
27–28 MiB lower with DSpark. By these ratios the cold-prefill distance to radiance reads 1.49 / 1.78 / 2.18×
against 1.77 / 2.03 / 2.35×; the headline rows move only with a canonical sweep on the shipped preset.

Disposition, by the rule fixed before the run (identity identical, prefill pass, neither decode side slower,
needle 9/9, capabilities 5/5 on every boot, memory ok): adopted as patch 130, on by default in the `qwen38` FP8
preset (`SGLANG_HIP_BF16_ATTN_SUM=0` restores the detour); groups of three ranks and more keep the FP32 detour,
where the argument of phase 0 does not hold. The other two-rank presets take the default after the same identity
check on their own boots.

### RAD-10c kernel — radiance's prefill attention kernel, built from source against this tree's two fp8 pools, returns the bits of the library's rows at ×1.05–1.07 of their time; the served kernel takes ×2.1 (exact) and ×3.4 (fp8 QK) of it at depth (2026-11-11)

RAD-10b's verdict was `port`. The kernel source is in the Apache-2.0 tree (`libr4d/r4d_attn_prefill_h256_gqa6.hip`,
revision 451b1368, "Copyright 2026 Deadcode and the radiance contributors"). It reads one interleaved K/V buffer
through a table of 16-token blocks; this tree keeps K and V in two fp8 buffers `[slot, kv head, 256]` with one slot
per token. The copy compiled here carries six source edits (V read from its own pool, the context length as an
argument, one static assert), its own argument header and its own launcher with block size 1, so every key is
found through one int32 table entry. `scripts/bench/bench_prefill_attention.py --port-ext` runs it beside the
library's rows and the served Triton extend kernel on the same operands in the libr4d sandbox
([receipts](profiling/rad10c-kernel-bench-2026-11-11/), 29 CPU checks before the run).

| 8192 queries behind 188K of prefix, card 0 | ms | over the library's row | served kernel over it | lowest cosine against fp64 |
|---|---|---|---|---|
| `port-exact` | 253.1 | ×1.049 | ×2.08 | 0.9999978 |
| `port-qk8` (fp8 QK product) | 155.9 | ×1.064 | ×3.37 | 0.99854 |
| `port-pv8` | 225.9 | ×0.994 | ×2.33 | 0.99189 |
| `port-qk8pv8` | 114.5 | ×1.000 | ×4.59 | 0.99114 |
| `port-qk8-scatter` (shuffled table) | 155.9 | ×1.000 of `port-qk8` | ×3.37 | 0.99854 |

All 35 ported rows on card 0 (seven shapes) and all 10 on card 1 (the two deep shapes) are bit-identical to the row
they reproduce; card 1 reads 253.6 and 156.8 ms for the two gated rows (×1.061, ×1.065). The per-token table costs
5–7 % on the exact and fp8-QK rows against the library's 16-token blocks and nothing on the rows with the fp8 PV
product. A shuffled table costs nothing more, so pool fragmentation is not a term. `port-exact` is as exact as the
served kernel's exact row and takes half its time; `port-qk8` is more exact than the served fp8-QK kernel (0.9917
lowest cosine in RAD-10b) at 0.30 of its time. With RAD-10b's slopes, the 197K cold prompt's prefix attention
projects to about 31 s (`qk8`) or 48 s (`exact`) against 101.6 s served, of a 184.4 s prefill.

Disposition, by the gate fixed before the run (`pass` on both cards): serving route behind
`SGLANG_HIP_PREFILL_ATTN=exact|qk8` from a development tree, then the serving A/B of RAD-10c. The one-pass kernel
reads the chunk's own keys and values from the pool as fp8 where the served path uses the BF16 tensors of the
chunk, so the serving quality gates decide; nothing is patched before them.

### RAD-10c shapes — the ported kernel holds at 389 odd shapes on both cards; the first run faulted on card 1 because the launch went to the calling thread's current card (2026-11-11)

The kernel bench timed row counts that are multiples of 64 behind contexts that are multiples of 16. A serving
route brings any row count, any prefix and pool slots in any order, so `scripts/bench/prefill_attn_port_shapes.py`
runs 389 (rows, prefix) shapes per card for the exact and the fp8-QK legs: an fp64 reference of sampled rows,
keys planted at the last context position, the last prefix position and the first chunk position, sentinel rows
around the output, fp8 NaN in every pool slot the table does not list, and a padded twin for every row count that
is not a multiple of 64 ([receipts](profiling/rad10c-port-shapes-2026-11-11/)).

| Each card, both cards equal | exact | fp8 QK |
|---|---:|---:|
| Calls | 389 | 389 |
| Lowest row cosine against fp64 (floor) | 0.9999975 (0.9999) | 0.99275 (0.98) |
| Lowest mean cosine of a call (floor) | 0.9999984 (0.9999) | 0.99922 (0.995) |
| Planted keys, lowest cosine | 1.0 | 1.0 |
| Padded twins bit-identical | 365 of 365 | 365 of 365 |

The first run passed on card 0 and died at the first call on card 1 with a GPU page fault (`Memory access fault
... Page not present`; no reset, no device loss). The binding took the current stream of the calling thread's
current card, card 0, and launched there with card 1's pointers. The kernel bench selects its card through device
visibility, where the card under test is always the current one, so it never ran that case. The binding now
holds a device guard built from the query tensor and takes that card's stream, as the in-tree extensions do; the
rebuilt extension passes on both cards while the test still leaves card 0 current during the card 1 run. A
serving rank makes its own card current, so the route would not have reached the fault, but the port must not
depend on that.

Disposition: gate `pass/pass` on the guarded build; the serving A/B boots only on a build whose hash the shape
log names.

### RAD-10c serving, no speculation — the ported kernel cuts cold prefill at 197K to ×0.68 (exact) and ×0.57 (fp8 QK) and fails the gate on the cache-hit turn, because it also takes the short extend (2026-11-11)

The ported kernel served every single-sequence extend of the `qwen38` no-speculation preset from a development
tree (`SGLANG_HIP_PREFILL_ATTN=exact|qk8`; a draft, not in the patch series). Six boots in the order control,
exact, fp8 QK, fp8 QK, exact, control: three cold prefills per depth, the canonical five-run decode sweep and the
capability probes on every boot, the needle grid and the cache-hit consistency probe on the first boot of each side
([receipts](profiling/rad10c-prefill-attn-serving-2026-11-11/)). Input tokens 7,331 / 58,483 / 197,326.

| Cold prefill, s (mean of two boots) | 7.3K | 58K | 197K |
|---|---:|---:|---:|
| Control | 2.639 | 28.788 | 170.964 |
| Exact | 2.601 (×0.986) | 24.172 (×0.840) | 116.330 (×0.680) |
| fp8 QK | 2.572 (×0.975) | 22.481 (×0.781) | 96.949 (×0.567) |

| First token on a cache hit, ms | 24 | 7.3K | 58K | 197K |
|---|---:|---:|---:|---:|
| Control | 58.1 | 110.8 | 114.4 | 115.0 |
| Exact | 57.1 | 114.3 | 215.1 | 507.9 |
| fp8 QK | 57.6 | 108.7 | 166.9 | 352.6 |

The two boots of a side agree within 0.2 s at 197K (116.245 and 116.415 s exact, 96.947 and 96.951 s fp8 QK,
170.916 and 171.012 s control). Decode is ×0.999 to ×1.001 of the control at every depth on both modes (29.59
against 29.61 tok/s at 197K). Capabilities are 5/5 on all six boots, the needle grid is 9/9 on all three sides,
every treatment boot logs the route on both ranks with no declined shape, and end-of-run VRAM per card sits inside
the controls' range. The consistency probe reads 7 of 8 hit comparisons beyond the noise floor on the control, 3
of 8 on exact and 6 of 8 on fp8 QK: it fails on this preset at baseline and the treatment is not worse.

The cache-hit turn is a short extend (35 new tokens behind a 7,296-token prefix at the 7.3K point). The control
serves it on the extend split-KV route, which takes up to 256 new tokens; its log carries that route's line and
no treatment boot does, because the ported route sits in front of it and takes every single-sequence extend. The
ported kernel's first token grows with the prefix (57 ms at 24 tokens, 508 ms at 197K on exact) and the split-KV
route's does not (115 ms).

Disposition, by the rule fixed before the run (first token on a hit at most ×1.10 or 20 ms above the control):
neither mode is adopted as measured. The cold-prefill gain and the unchanged decode stand, so the route gets a
minimum row count (`SGLANG_HIP_PREFILL_ATTN_MIN_ROWS`, already in the development tree), set per mode from a
kernel bench by row count, and the same six-boot protocol is repeated with it before the DSpark phase.

### RAD-10c rows — the ported kernel is at or below ×0.72 of the served extend kernel at every row count from 257 up, so the route starts at 257 rows on both modes (2026-11-11)

Kernel bench by row count in the sandbox, no server: the served extend kernel (Triton, fp8 QK) against the ported
kernel in both modes, behind prefixes of 8,192 / 65,536 / 196,608 tokens on card 0 and the 196,608 column again
on card 1 ([receipts](profiling/rad10c-rows-bench-2026-11-11/)). Rule fixed before the run: per mode, the
smallest tested row count from 257 up from which the ported row is at most the served row plus 0.5 ms in every
measured cell, at that and every larger row count.

| ms per call, 196,608-token prefix, card 0 | 257 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|---:|
| Served | 38.61 | 41.50 | 83.07 | 128.02 | 260.49 | 522.39 |
| Exact | 26.60 (×0.689) | 26.94 (×0.649) | 31.51 (×0.379) | 63.56 (×0.496) | 126.88 (×0.487) | 252.71 (×0.484) |
| fp8 QK | 17.22 (×0.446) | 17.55 (×0.423) | 20.12 (×0.242) | 39.77 (×0.311) | 78.97 (×0.303) | 155.87 (×0.298) |

Behind 65,536 tokens the exact mode reads ×0.396 to ×0.675 and fp8 QK ×0.254 to ×0.439; behind 8,192 tokens
(257, 1024 and 8192 rows) ×0.450 to ×0.719 and ×0.262 to ×0.447. Card 1 repeats the deep column at ×0.406 to
×0.681 and ×0.245 to ×0.443. All 21 gated cells hold on both modes and no larger row count breaks a smaller one.

Reported only, 1 / 64 / 256 rows behind 196,608 tokens: 27.5 / 27.4 / 26.4 ms exact and 17.3 / 17.2 / 17.2 ms
fp8 QK against 37.3 / 37.2 / 37.9 ms. Neither kernel gets cheaper below 512 rows at this prefix. In serving
these row counts belong to the extend split-KV route, which the bench does not time and which answered the
cache-hit turn in 115 ms where the ported route took 508 ms.

Disposition: `SGLANG_HIP_PREFILL_ATTN_MIN_ROWS=257` on both modes, so the ported route starts where the split-KV
route ends. The six-boot serving A/B is repeated with it.

### RAD-10c serving with the 257-row minimum — cold prefill ×0.68 (exact) / ×0.57 (fp8 QK) at 197K with the cache-hit turn back at the control's 115 ms; both modes pass once the memory line pairs boots of equal request history (2026-11-11)

The six-boot no-speculation A/B again, qwen38 at `--random-seed 7` from the dev tree with
`SGLANG_HIP_PREFILL_ATTN_MIN_ROWS=257`: `ctl1 / ex1 / qk1` with the quality probes, then `qk2 / ex2 / ctl2`
([receipts](profiling/rad10c-prefill-attn-minrows-serving-2026-11-11/)).

| cold prefill, s (mean of two boots) | 7,331 | 58,483 | 197,326 input tokens |
|---|---:|---:|---:|
| Served extend kernel | 2.644 | 28.770 | 171.433 |
| Ported kernel, exact | 2.601 (×0.984) | 24.105 (×0.838) | 116.184 (×0.678) |
| Ported kernel, fp8 QK | 2.576 (×0.974) | 22.395 (×0.778) | 97.005 (×0.566) |

The two boots of a side agree within 0.3 % in every cell. The first token on a cache hit, the row that failed
the previous run at 508 ms, reads 58.6 / 111.4 / 115.5 / 108.1 ms (exact) and 58.8 / 111.2 / 115.5 / 115.3 ms
(fp8 QK) against 58.2 / 111.1 / 115.5 / 110.1 ms at 24 / 7,331 / 58,483 / 197,326 tokens: every boot logs the
extend split-KV route after the sweep, the ported route is active on every treatment boot, absent on both
controls, and never declines. Canonical decode is ×0.999 to ×1.000 (exact) and ×1.000 to ×1.005 (fp8 QK).
Capabilities pass 5/5 on all six boots, the needle grid finds 9/9 on `ctl1`, `ex1` and `qk1` (deepest prompt
208,296 tokens), and the cache-hit consistency probe counts 3 (exact) and 6 (fp8 QK) of 8 comparisons beyond the
fresh-fresh floor against the control's 7.

The gate line as run reads `fail:memory` on both modes, and the cause is the summary, not the route. It compared
each treatment boot with the mean of the two control boots, but a boot that served the consistency and needle
requests ends about 180 MiB higher than a short boot on the control too (`ctl1` 30,316 / 30,083 MiB, `ctl2`
30,135 / 29,901 MiB per card), so the control's own quality boot sits 91 MiB above that mean and fails the 64 MiB
bar. Paired by request history the treatment reads −4 / −4 MiB on both quality boots and +2 / +3 MiB at most on
the short boots. The receipts keep the as-run summary beside the re-read; every row other than the two gate
values is equal between them.

Disposition: both modes pass the no-speculation phase from 257 rows. The DSpark phase runs fp8 QK, the faster
mode and the QK arithmetic the preset's extend kernel already uses, with the same memory pairing fixed in its
summary before the run. The preset does not change until that phase passes.

### RAD-10c under DSpark — fp8 QK from 257 rows: cold prefill ×0.56 at 197K, verify cycle and accept length unchanged, gate pass (2026-11-11)

Four boots of the qwen38 DSpark preset at `--random-seed 7` from the dev tree, control / treatment /
treatment / control (`dctl1 / dtr1 / dtr2 / dctl2`), the treatment with the ported kernel in fp8 QK mode and
`SGLANG_HIP_PREFILL_ATTN_MIN_ROWS=257` ([receipts](profiling/rad10c-prefill-attn-minrows-dspark-2026-11-11/)).
Gates fixed before the run: pooled accept ratio at least 0.99, cycle at most ×1.005, prefill bars as in the
no-speculation phase, capabilities, needle, route lines, VRAM within 64 MiB of the control boot of equal request
history.

| mean of two boots | 24 | 7,331 | 58,483 | 197,326 input tokens |
|---|---:|---:|---:|---:|
| Cold prefill, served extend kernel, s | | 2.751 | 29.401 | 173.934 |
| Cold prefill, ported kernel fp8 QK, s | | 2.617 (×0.951) | 22.720 (×0.773) | 98.045 (×0.564) |
| Verify cycle, served extend kernel, ms | 45.37 | 46.07 | 48.12 | 54.49 |
| Verify cycle, ported kernel fp8 QK, ms | 45.38 (×1.000) | 46.06 (×1.000) | 48.24 (×1.003) | 54.51 (×1.000) |

The prefill is faster on every boot at every depth; the 7,331-token ratio carries one slow control run (2.87 s),
the no-speculation phase read ×0.974 there. The greedy accept probe pools 96 paired documents (two disjoint sets
of 48, 300 tokens each): 3.804 tokens per verify on the control, 3.806 on the treatment, ×1.0007 with a 95 %
interval of 0.981 to 1.020 over the documents; the two sets read ×0.982 and ×1.020, opposite signs. The sampled
ladder's accept length repeats to the digit between the two boots of a side. Capabilities pass 5/5 on four
boots, the needle grid finds 9/9 on `dctl1` and `dtr1`, the ported route is active on both treatment boots,
absent on both controls and never declines, and the treatment ends at the control's VRAM to the MiB on both
cards for both request histories.

Disposition: fp8 QK from 257 rows passes the no-speculation and the DSpark phase. It becomes the qwen38 preset
default with the numbered port patch once the queued Flint jobs, which read the live tree, have ended; the
canonical sweep is re-measured before the README rows change. The exact mode stays behind the same switch.

### RAD-30b — the BF16 attention-sum wire on Flint: greedy output equal to the token on eight boots, cold prefill ×0.84 / ×0.89 / ×0.93 at 7.3K / 58K / 197K, no-spec decode +1.1–1.3 %, DFlash2 cycle and accept length unchanged (2026-11-11)

Eight boots of the `flint` FP8 preset from the live tree at 98 patches, every boot `--random-seed 7`: no-spec
control / wire / wire / control, then the same order with the Flint-DFlash2 drafter. `flint.py` declares the
default attention update, so the control sums the two ranks' attention outputs through FP32; the treatment sets
patch 130's switch `SGLANG_HIP_BF16_ATTN_SUM=1` in the launcher's environment, and the driver reads the switch
and the route's log lines on every boot ([receipts](profiling/flint-bf16-wire-2026-11-11/), final line
`identity-identical:prefill-pass:nospec-ok:needle-same:dflash-ok:accept-identical:memory-ok`). This re-measures
the earlier Flint result (the model-level opt-out, null within 2 %, "Flint A/Bs"): that comparison was
decode-only on RCCL with a BF16 KV cache and had no cold-prefill row.

Identity, greedy, across the four no-spec boots: canonical sweep 4/4 texts, forced 400-token ladder 4/4, six
prompts at short depth 6/6, six with a 182,466-token document 6/6, and the deep pass repeated on each boot behind
a cache flush 6/6. No boot stands alone on any cell (FLINT-4b had one control boot apart on one text). With the
drafter the canonical texts agree 4/4 and the 48 documents of the paired accept probe agree 48/48 in text and
verify count, 14,400 tokens over 5,137 verifies on all four boots.

| Cold prefill, mean of two boots | 7,321 tokens | 58,473 tokens | 197,315 tokens |
|---|---:|---:|---:|
| No-spec, FP32 detour | 0.924 s | 10.483 s | 64.700 s |
| No-spec, BF16 wire | 0.777 s (×0.841) | 9.316 s (×0.889) | 60.409 s (×0.934) |
| DFlash2 boots, FP32 detour | 0.987 s | 10.550 s | 64.753 s |
| DFlash2 boots, BF16 wire | 0.843 s (×0.854) | 9.309 s (×0.882) | 60.440 s (×0.933) |

The wire takes 0.15 / 1.17 / 4.29 s off the no-spec prefill (median of three runs per boot; the DFlash2 rows are
means of two runs). Every wire boot is faster than every control boot at every depth.

| Decode, mean of two boots | 14 (cycle: 24) | 7.3K | 58K | 197K |
|---|---:|---:|---:|---:|
| No-spec canonical, FP32 detour, tok/s | 45.22 | 44.51 | 43.14 | 39.34 |
| No-spec canonical, BF16 wire, tok/s | 45.73 (×1.011) | 45.06 (×1.012) | 43.71 (×1.013) | 39.79 (×1.011) |
| No-spec forced 400 tokens, wire over detour | ×1.010 | ×1.011 | ×1.013 | ×1.017 |
| DFlash2 cycle, FP32 detour, ms | 36.92 | 39.35 | 44.13 | 60.21 |
| DFlash2 cycle, BF16 wire, ms | 36.83 (×0.998) | 39.36 (×1.000) | 44.18 (×1.001) | 60.18 (×1.000) |
| DFlash2 canonical, wire over detour | ×0.999 | ×1.002 | ×1.000 | ×0.999 |

Every no-spec wire boot is above every control boot on both ladders at every depth; the gate reads `ok` and not
`faster` because the forced ladder gains 0.97 % at 14 tokens, under its 1 % bar. With DFlash2 the accept length
is 2.12 / 2.92 / 3.10 / 4.92 on all four boots and the cycle does not move, where qwen38's DSpark cycle read
×0.98. Needle 11/12 on a wire boot and on a control boot with the same cell missed on both (32,768 tokens at
depth 0.9), text capabilities 3/3 on all eight boots without a repeat, VRAM at the end of an arm equal to its
control's (29,420 MiB per card without speculation, 29,645 with DFlash2, 1 MiB apart at most).

Disposition, by the rule fixed before the run (identity identical or matched, prefill pass, no-spec ok or faster,
needle same or more, DFlash2 ok or faster, accept identical or within, quality and memory hold): adopted as the
`flint` launcher default (`SGLANG_HIP_BF16_ATTN_SUM=0` restores the detour) once FLINT-7 read `rounding`, the
verdict a Flint preset change waited for. The earlier decode reading (+1–2 %, inside that triple's noise) agrees
with the +1.1–1.3 % of these four boots; the prefill gain is new. README rows move only with a Flint canonical
sweep on the shipped preset. The other two-rank presets whose models keep the default update, nemotron-omni
first, take the default only after their own identity check.

### FLINT-7 — where Flint's cache-state shift starts: the first attention output differs by rounding (0.02–0.03 % relative L2 on 2.7 % of elements), two layers later the difference is 12 %; verdict rounding (2026-11-11)

Two bare `flint` boots from a development tree (the live tree plus a dump hook that is off without its switch):
a BF16 KV pool (`KV_DTYPE=auto`, the judged arm: stored keys and values equal the computed ones) and the preset
(fp8 pool, reported). On each boot the 15-token probe prompt runs from a flushed cache (15 new / 0 cached), again
from a flushed cache, and after one chat (14 / 1). Both ranks dump the attention input, q, k, v, the attention
output, the output projection, the MLP input and the MLP output of every layer and the model output, 393 stages
([receipts](profiling/flint-stage-dump-2026-11-11/), final line `measured:rounding`; the dumps stay under
`/data/logs/flint-stage-dump-2026-11-11/`). The rule was fixed before the run: the first stage at which the 14
rows both states compute differ reads `rounding` at 1e-3 relative L2 or less and `defect` at 1e-2 or more, on
the BF16 arm; the two flushed-cache runs must be bit-equal at every stage.

| 14 shared rows, 14 / 1 against 15 / 0, relative L2 (rank 0 / rank 1) | BF16 KV pool | Preset (fp8 pool) |
|---|---:|---:|
| Flushed-cache repeat, stages unequal | 0 / 0 | 0 / 0 |
| Layer 0 attention input, q, k, v | equal | equal |
| Layer 0 attention output | 0.00018 / 0.00030 | 0.0102 / 0.0089 |
| Layer 0 attention output, share of elements differing | 2.6 % / 2.7 % | 69 % / 66 % |
| Layer 0 output projection | 0.0006 / 0.0009 | 0.0057 / 0.0060 |
| Layer 0 MLP output (dense) | 0.010 / 0.012 | 0.029 / 0.030 |
| Layer 1 attention output | 0.023 / 0.022 | 0.047 / 0.045 |
| Layer 2 MLP output (first MoE layer) | 0.12 / 0.12 | 0.14 / 0.15 |
| MLP output at layers 4, 8, 16, 24, 32, 40 | 0.08–0.23 | 0.08–0.23 |
| Model output | 0.119 / 0.119 | 0.159 / 0.159 |
| Largest top-1 shift, nats (positions) | 0.234 (24) | 0.203 (22) |

On the BF16 arm the two states feed layer 0's attention bit-equal inputs, queries, keys and values, and its
output differs on 2.7 % of the elements, on 0.5 % by more than one BF16 step (largest element difference 0.0078),
under the 1e-3 bar on both ranks. A different summation order between fifteen new rows and fourteen new rows
over one cached token would produce a difference of this kind; the dump does not record which attention route
served each state, so that cause is not measured. Token 0's row, computed in the cold run and in the request
that left it in the cache, and the two flushed-cache runs are equal at all 393 stages. The dense MLP of layer 0
turns the difference into 1 %, layer 2 (the first MoE layer) into 12 %, and it stays between 8 and 23 % through
the stack to 12 % at the model output; the same request moves the top-1 log-probability by up to 0.234 nats. The
routed expert sets are not in the dump either, so the cause of the jump at the first MoE layer is not measured.

On the preset the first difference is larger, 0.9–1.0 % on two thirds of the elements, the label `defect:L00-attn`
by the bars. The rule placed this arm outside the judgment before the run: there the cached token's key and value
are read back from the fp8 pool while the flushed run computes them in BF16, a known lossy difference of the
fp8 KV preset. From layer 2 on, both arms sit in the same band and the shift at the output has the same size, as
the KV control boots found.

FLINT-7b accounts for the preset's 1 % on the CPU. An fp64 reference of layer 0's attention, built from the dumped q,
k, v and the checkpoint's sink logits and rounded to BF16, reproduces the flushed-cache output at 0.058 % / 0.093 %
relative L2 (rank 0 / rank 1; the bar for a usable reference was 0.1 %). Against the 14 / 1 output of each arm
([receipt](profiling/flint-stage-dump-2026-11-11/layer0-reference.json)):

| reference for the 14 shared rows | preset, rank 0 / 1 | BF16 KV pool, rank 0 / 1 |
|---|---|---|
| keys and values as dumped | 1.025 % / 0.889 % | 0.057 % / 0.092 % |
| token 0's key and value rounded to e4m3 | 0.592 % / 0.399 % | 0.749 % / 0.793 % |
| the same, and the query rounded to e4m3 for token 0's score | 0.059 % / 0.094 % | 1.025 % / 0.886 % |
| every key and value rounded to e4m3 | 2.783 % / 2.628 % | 2.823 % / 2.721 % |

The registered hypothesis, fp8 storage of the cached token's key and value, misses the 0.1 % bar: it leaves 0.4–0.6 %.
The rest is the query. Under `SGLANG_EXTEND_FP8_QK=1` (patch 108) the extend kernel rounds the query to e4m3 for
scores against pool keys; that term was added from the kernel source after the first reading, with no fitted
parameter. With both, the reference meets the preset's 14 / 1 output at its own floor on both ranks, and the predicted
difference between the two cache states (1.025 % / 0.887 %) equals the measured one (1.024 % / 0.885 %). Verdict
`explained`: the preset's first-stage difference is the fp8 pool read plus the fp8 QK product, both chosen, and the
kernel computes what its source says. Token 0 carries 6.8 % / 9.8 % of the attention mass on these rows, the sink
71 % / 58 %.

The same source read shows a rounding this dump cannot exercise: on an fp8 pool the softmax weights are cast to e4m3
before the value product, so a weight under 0.1 % of the row's running maximum leaves the numerator. With one cached
token the weight is exactly 1. Whether it matters at depth is not measured; it is queue item R97-S
([spec](../experiments/21-fp8-pool-softmax-weight-rounding.md)).

Disposition: verdict `rounding`. The cache-state shift on Flint is a rounding difference at the first attention
output amplified by the model, not a kernel defect: no preset change for it, FLINT-6's question closes with this
profile, and Flint preset changes are open again (RAD-30b). Greedy Flint text is sensitive to rounding-level
changes in general, which is why its identity gates read four boots per cell.

### FLINT-4b — the in-graph custom all-reduce on Flint: no-spec decode +2.6 % at every depth, DFlash2 cycle unchanged, texts equal wherever the controls repeat themselves (2026-11-11)

Third start, the whole matrix under one method: eight boots of the `flint` preset at `--random-seed 7`, RCCL and
the custom all-reduce in both orders for DFlash2 (`rccl1 / car1 / car2 / rccl2`) and for no-spec
([receipts](profiling/flint-custom-ar-v3-2026-11-11/)).

| no-spec canonical decode, tok/s | 14 | 7,321 | 58,473 | 197,315 input tokens |
|---|---|---|---|---|
| RCCL, two boots | 44.25 / 44.20 | 43.58 / 43.41 | 42.20 / 42.12 | 38.31 / 38.30 |
| custom all-reduce, two boots | 45.28 / 45.49 | 44.51 / 44.71 | 43.27 / 43.31 | 39.29 / 39.33 |
| ratio of the means | ×1.026 | ×1.026 | ×1.027 | ×1.026 |

Every custom boot is above every RCCL boot at every depth. The DFlash2 sampled-ladder cycle is 37.03 / 39.30 /
44.06 / 59.19 ms on RCCL and 37.04 / 39.36 / 44.12 / 59.11 ms on the custom path (×1.000 / ×1.002 / ×1.001 /
×0.999), with the accept length equal to the digit at every depth; the canonical DFlash2 rows repeat within 0.5 %
on all five boots. Cold prefill is ×1.004 / ×1.000 / ×0.999 at 7.3K / 58K / 197K (full chunks exceed the staging
buffer and stay on RCCL). The paired greedy accept probe reads 2.803 against 2.804 over 48 documents: `car1`,
`car2` and `rccl2` return the same 48 texts and verify counts, and `rccl1` differs from all three on one document,
so the lone difference is the control's own repeat. Of six no-spec greedy prompts the two RCCL boots agree on five
and the custom boots return those five texts; the two custom boots agree on all six. The request matrix passes
10/10 on all eight boots and is byte-identical across sides, the needle grid finds 11 of 12 cells on both sides
(deepest prompt 189,815 tokens), and VRAM growth per card is within 1 MiB of the controls.

Disposition, by the rule fixed before the run (one side passes, the other is not slower, prefill, quality and
memory hold): the custom all-reduce becomes the `flint` preset default with `ENABLE_CUSTOM_ALL_REDUCE=0` as the
restore knob. The gain is on the no-spec path, which is the path a true 256K request takes; the DFlash2 path
neither gains nor loses.

### Canonical sweep with patches 121–130 in the preset: DSpark 60.7 / 81.0 / 74.5 / 60.6 tok/s, no speculation 35.6 / 34.9 / 33.3 / 29.9, the 197K cold prefill in 171–173 s (2026-11-11)

Shipped `qwen38` preset from the live tree (98 patches, launcher defaults), `decode_ab.py` with five runs of 80
tokens, EOS on, thinking off, four boots: DSpark (the preset), the DFlash2 comparison drafter on the preset's
in-graph all-reduce, the same on RCCL (`ENABLE_CUSTOM_ALL_REDUCE=0`), and `QWEN38_SPEC=0`. The one change against the
previous canonical sweep is patch 130, the BF16 wire for the two-rank attention sum (RAD-30).

| arm | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DSpark (preset), median | 60.675 | 80.951 | 74.495 | 60.555 |
| DSpark, previous canonical row (patches 121–129) | 59.628 | 79.822 | 73.089 | 59.471 |
| no speculation, median | 35.594 | 34.876 | 33.291 | 29.854 |
| no speculation, previous canonical row | 35.022 | 34.320 | 32.744 | 29.181 |
| DSpark / no speculation | 1.70× | 2.32× | 2.24× | 2.03× |
| DFlash2 drafter, in-graph all-reduce, median | 80.564 | 78.368 | 71.373 | 58.189 |
| DFlash2 drafter, RCCL, median | 79.520 | 77.599 | 70.615 | 57.748 |
| DFlash2 drafter, in-graph all-reduce, cold first run | 81.16 | 77.94 | 59.62 | 57.73 |
| completion tokens, DSpark | 80 | 38 | 33 | 37 |
| completion tokens, no speculation and both DFlash2 boots | 80 | 38 | 47, then 46 | 37 |

Every arm decodes the previous sweep's token counts on every run, so each row compares kernels: DSpark +1.8 % /
+1.4 % / +1.9 % / +1.8 %, no speculation +1.6 % / +1.6 % / +1.7 % / +2.3 %, DFlash2 +1.9 % / +1.8 % / +2.0 % /
+1.4 % (+1.8 % / +2.0 % / +1.7 % / +1.5 % on RCCL). RAD-30's A/B read +1.2–1.7 % without speculation and a DSpark
cycle of ×0.98. Cold prefill at 7.3K / 58K / 197K is 2,779 / 2,035 / 1,155 tok/s without speculation (2.64 / 28.74 /
170.88 s) and 2,720 / 1,996 / 1,138 on the DSpark server (2.69 / 29.30 / 173.33 s): time ×0.84 / ×0.88 / ×0.93 of
the previous sweep on both servers, the A/B's ratios. Pools are unchanged: 428,579 tokens with DSpark, 732,790
without speculation. Each server logs the wire's active line on both ranks at boot and after its sweep.

The DFlash2 pair reads ×1.013 / ×1.010 / ×1.011 / ×1.008 for the in-graph all-reduce on the medians and ×1.013 /
×1.013 / ×1.010 / ×1.013 on the cold first runs, on equal token counts. The route probe passes 10 of 10 on all four
servers with three concurrent requests among its cases; the capability probe passes 5 of 5 on the three speculative
servers. Mean accept length over the sweep's decode batches: 3.31 with DSpark, 3.34 with DFlash2.

Against vllm-radiance: no speculation 0.99 / 1.00 / 1.01 / 1.02× (from 1.01–1.04×), level at 24 and 7.3K tokens
and 1–2 % behind at depth. DFlash2 on the cold first runs, which carry radiance's completion tokens (80 / 38 / 47 /
37): 1.23 / 1.28 / 1.47 / 1.58× behind (from 1.26 / 1.30 / 1.50 / 1.60×). Cold prefill is 1.49 / 1.78 / 2.18×
behind (from 1.77 / 2.03 / 2.35×).

Receipts: `qwen38-27b-fp8/{decode,capabilities,route}-canonical-<arm>-2026-11-11-98p.json` for `dspark`, `dflash2`,
`dflash2-rccl` and (decode, route) `nospec`, `prefill-canonical-{dspark,nospec}-2026-11-11-98p.json`. These are the
README and results.json rows.

### Flint canonical sweep at 98 patches: no speculation 45.3 → 38.6 tok/s from 14 to 219K input tokens, DFlash2 104.2 → 49.2, the 197K cold prefill in 64.6 s; the request matrix reads 9/10 because the logit-bias case loops inside Flint's reasoning (2026-11-11)

Shipped `flint` preset from the live tree (98 patches, launcher defaults), `decode_ab.py` with five runs of 80
tokens and EOS, three boots in one session: the preset, the preset with `ENABLE_CUSTOM_ALL_REDUCE=0`, and the
preset with the Flint-DFlash2 drafter.

| decode tok/s (TTFT ms) | 14 | 7,321 | 58,473 | 116,934 | 197,315 | 219,238 input tokens |
|---|---|---|---|---|---|---|
| no speculation (preset) | 45.3 (74) | 44.5 (85) | 43.1 (134) | 41.4 (205) | 39.2 (304) | 38.6 (363) |
| no speculation, RCCL | 44.2 (78) | 43.6 (87) | 41.7 (153) | 40.5 (208) | 38.2 (305) | 37.8 (344) |
| DFlash2 | 104.2 (74) | 74.2 (84) | 66.4 (136) | 63.7 (202) | 51.2 (308) | 49.2 (336) |

The custom all-reduce reads +2.1 to +3.4 % over RCCL in this single-order pair (FLINT-4b measured ×1.026 in both
orders). Cold prefill without speculation is 0.93 / 10.52 / 64.57 s at 7,321 / 58,473 / 197,315 tokens (7,902 /
5,559 / 3,056 tok/s). The pool holds 1,044,688 full-attention tokens (571,159 with the drafter loaded). The
capability probe passes basic, tool call and thinking on all three boots. The DFlash2 rows depend on the
continuation and are a single order; the preset stays without a drafter.

The request matrix passes 9 of 10 cases on all three boots: the `logit-bias` case returns an empty answer. One
bare boot isolates it ([receipts](profiling/flint-logit-bias-diag-2026-11-11/)): the unbiased request answers
`Paris` in every prefix-cache state, and across nine biased generations no banned id is emitted and the word never
appears in the reasoning or the answer. Flint has no thinking switch, so the ban also applies inside the reasoning
it always emits, and the greedy reasoning circles around the word it cannot write. From a flushed cache (15 new /
0 cached prompt tokens) it runs out of budget with no answer, at 1,040 and at 4,112 tokens; after one short chat
(14 new / 1 cached) it stops after 311 tokens and answers `Par...`. The two paths part at reasoning token 22,
where three candidates sit within 0.28 nats; over the 22 shared tokens the top-1 log-probability moves by up to
0.20 nats and a second candidate by up to 0.70 nats between the two states. A health check does not add a cached
token. The first request with this prompt read 15 / 0 on the three canonical boots and 14 / 1 on the eight
FLINT-4b boots, which is why that matrix read 10/10.

Disposition: the ban works; the failing case is the probe's, which demands a non-empty answer from a model that
reasons under the ban. The case is to be judged on the ban itself (the unbiased answer starts with the word, the
biased generation is non-empty and never contains it).

Three control boots measure where the shift with one cached token comes from
([receipts](profiling/flint-kv-control-2026-11-11/)), under a rule fixed before the run: an arm removes the shift
when its largest top-1 move is at most one fifth of the preset's over the positions both share. Neither lossy
path is the source. The preset reads 0.203 nats over 22 positions, `EXTEND_FP8_QK=0` 0.230 and a BF16 KV pool
(`KV_DTYPE=auto`) 0.234, at the same uncertain positions in all three arms, and every arm repeats itself to the
token from a flushed cache (0.000 nats). Verdict `unexplained`: a request whose first prompt token comes from
the cache computes different numbers from a fully fresh one for a reason other than fp8 storage or the fp8 QK
dot. The per-layer search for the first diverging stage is FLINT-7 above: a rounding difference at the first
attention output, amplified by the model.
The fixed request matrix passes 10/10 on the preset boot from a flushed cache and 10/10 after one chat.

Receipts: `flint-fp8/{decode,capabilities,route}-canonical-<arm>-2026-11-11-98p.json` for `nospec`, `nospec-rccl`
and `dflash2`, `prefill-canonical-nospec-2026-11-11-98p.json`. These are the README and results.json rows.

### Canonical sweep with patches 121–131 in the preset: the 197K cold prefill in 97–98 s (from 171–173 s), no speculation 35.6 / 34.9 / 33.3 / 29.9 tok/s, DSpark 60.7 / 81.3 / 53.6 / 60.5 with the 58K cell on a new continuation (2026-11-11)

Shipped `qwen38` preset from the live tree (99 patches, launcher defaults), `decode_ab.py` with five runs of 80
tokens, EOS on, thinking off, four boots: DSpark (the preset), the DFlash2 comparison drafter on the preset's
in-graph all-reduce, the same on RCCL (`ENABLE_CUSTOM_ALL_REDUCE=0`), and `QWEN38_SPEC=0`. The one change against the
previous canonical sweep is patch 131, the one-pass HIP prefill attention kernel with the fp8 QK product for extends
of 257 rows or more (RAD-10c).

| arm | 24 | 7,331 | 58,483 | 197,326 |
|---|---:|---:|---:|---:|
| DSpark (preset), median | 60.736 | 81.257 | 53.612 | 60.518 |
| DSpark, previous canonical row (patches 121–130) | 60.675 | 80.951 | 74.495 | 60.555 |
| no speculation, median | 35.574 | 34.857 | 33.259 | 29.868 |
| no speculation, previous canonical row | 35.594 | 34.876 | 33.291 | 29.854 |
| DSpark / no speculation | 1.71× | 2.33× | 1.61× | 2.03× |
| DFlash2 drafter, in-graph all-reduce, median | 80.685 | 86.225 | 76.787 | 58.282 |
| DFlash2 drafter, in-graph all-reduce, previous canonical row | 80.564 | 78.368 | 71.373 | 58.189 |
| DFlash2 drafter, RCCL, median | 79.596 | 85.024 | 75.769 | 57.576 |
| DFlash2 drafter, in-graph all-reduce, cold first run | 81.24 | 85.75 | 76.09 | 57.58 |
| completion tokens, DSpark | 80 | 38 | 46, then 47 (was 33) | 37 |
| completion tokens, no speculation | 80 | 38 | 46 (was 47, then 46) | 46, then 37 (was 37) |
| completion tokens, both DFlash2 boots | 80 | 38 | 46 (was 47, then 46) | 37 |
| cold prefill, DSpark server, s | | 2.591 | 22.611 | 97.918 |
| cold prefill, DSpark server, previous sweep, s | | 2.695 | 29.297 | 173.329 |
| cold prefill, no speculation, s | | 2.569 | 22.335 | 97.369 |
| cold prefill, no speculation, previous sweep, s | | 2.638 | 28.738 | 170.880 |

Cold prefill is the row patch 131 moves: time ×0.961 / ×0.772 / ×0.565 on the DSpark server and ×0.974 / ×0.777 /
×0.570 without speculation (2,829 / 2,587 / 2,015 and 2,854 / 2,618 / 2,027 tok/s), the ratios of the RAD-10c gates
(×0.951 / ×0.773 / ×0.564). Decode without speculation is unchanged, ×0.999 / ×0.999 / ×0.999 / ×1.000, and the
DSpark cells at 24, 7,331 and 197,326 tokens decode the previous sweep's token counts at ×1.001 / ×1.004 / ×0.999.
Pools are unchanged: 428,579 tokens with DSpark, 732,790 without speculation. Each server logs the kernel's route
line on both ranks with zero declines after its sweep, next to the decode-kernel and wire lines of the previous
sweep; the RCCL boot logs four RCCL reductions and no custom one.

The DSpark cell at 58,483 tokens is a different text. The previous sweeps stopped after 33 tokens on all five runs
(73.8–74.8 tok/s). This sweep stops after 46 tokens on the cold run (78.0 tok/s) and after 47 tokens on the four
cache-hit runs (53.4 / 53.6 / 53.6 / 53.7), so the 53.6 median and the 74.5 before it measure two continuations and
the ratio ×0.72 is not a kernel ratio. The sweep is greedy (temperature 0). The fp8 QK product changes the prefix state by
rounding, and a greedy continuation that sits at a near-tie can leave it: the same boot's cold and cache-hit runs
already differ by one token. What is measured for this kernel on the DSpark path is the RAD-10c gate above (four boots): verify cycle
48.12 → 48.24 ms at 58K (×1.003, ×1.000 at the other depths) and pooled greedy accept length 3.804 → 3.806 tokens per
verify over 96 paired documents (×1.0007, 95 % interval 0.981–1.020). CANON-VC (below) then measured the counts
with a verify count per run in the receipt: 9, 12 and 18 verifies for the 33-, 46- and 47-token texts (3.67, 3.83
and 2.61 tokens per verify) at a 47.7–47.9 ms cycle with the kernel on or off.

The DFlash2 medians at 7,331 and 58,483 tokens are +10.0 % and +7.6 % on equal token counts (38 and 46): the decode
time is 43.0 ms and 44.5 ms shorter, about one draft-and-verify cycle, while the 24-token and 197K cells repeat to
×1.002. The verify rows are below the kernel's 257-row minimum, so this reads as one cycle fewer on a state that
differs by rounding, not as a kernel gain; CANON-VC covered the DSpark boots only, so this stays a reading. The DFlash2 pair reads ×1.014 /
×1.014 / ×1.013 / ×1.012 for the in-graph all-reduce on the medians and ×1.016 / ×1.013 / ×1.013 / ×1.012 on the cold
first runs, on equal token counts. The route probe passes 10 of 10 on all four servers with three concurrent
requests among its cases; the capability probe passes 5 of 5 on the three speculative servers.

Against vllm-radiance: no speculation 1.00 / 1.00 / 1.01 / 1.02× (unchanged). DFlash2 on the cold first runs: 1.23 /
1.16 / 1.16 / 1.58× behind (from 1.23 / 1.28 / 1.47 / 1.58×); the 58K cell decodes 46 tokens against radiance's 47
on every run of this sweep, so it is not an equal-work cell, and the 7.3K cell moved by the one cycle above. Cold
prefill is 1.45 / 1.39 / 1.24× behind (from 1.49 / 1.78 / 2.18×).

Receipts: `qwen38-27b-fp8/{decode,capabilities,route}-canonical-<arm>-2026-11-11-99p.json` for `dspark`, `dflash2`,
`dflash2-rccl` and (decode, route) `nospec`, `prefill-canonical-{dspark,nospec}-2026-11-11-99p.json`. These are the
README and results.json rows.

### Flint canonical sweep at 99 patches with the BF16 attention-sum wire in the preset: no speculation 45.9 → 39.2 tok/s from 14 to 219K input tokens, the 197K cold prefill in 60.5 s (from 64.6 s), DFlash2 unchanged, request matrix 10/10 (2026-11-11)

Shipped `flint` preset from the live tree (99 patches, launcher defaults), `decode_ab.py` with five runs of 80
tokens and EOS, three boots in one session in the order Flint-DFlash2 drafter, preset, preset with
`ENABLE_CUSTOM_ALL_REDUCE=0`. New against the 98-patch sweep above: the launcher exports
`SGLANG_HIP_BF16_ATTN_SUM=1` for this preset (RAD-30b), and every boot logs the wire on both ranks. Patch 131's
prefill kernel is a qwen38 default; the Flint launcher does not export its switch. Every run of every cell is 80
tokens here and in the 98-patch receipts, so the rows compare on equal token counts.

| decode tok/s (TTFT ms) | 14 | 7,321 | 58,473 | 116,934 | 197,315 | 219,238 input tokens |
|---|---|---|---|---|---|---|
| no speculation (preset) | 45.9 (74) | 45.0 (85) | 43.7 (139) | 42.0 (212) | 39.7 (313) | 39.2 (363) |
| of the 98-patch row | ×1.012 | ×1.012 | ×1.013 | ×1.015 | ×1.012 | ×1.015 |
| no speculation, RCCL | 44.5 (80) | 43.7 (90) | 42.3 (139) | 40.6 (206) | 38.5 (309) | 38.0 (341) |
| of the 98-patch row | ×1.006 | ×1.003 | ×1.015 | ×1.004 | ×1.008 | ×1.007 |
| DFlash2 | 103.7 (74) | 74.1 (84) | 66.5 (134) | 63.7 (206) | 51.1 (306) | 49.3 (334) |
| of the 98-patch row | ×0.996 | ×0.998 | ×1.002 | ×1.000 | ×0.998 | ×1.002 |

Cold prefill without speculation is 0.78 / 9.34 / 60.49 s at 7,321 / 58,473 / 197,315 tokens (9,389 / 6,258 / 3,262 tok/s), ×0.842 / ×0.888 / ×0.937 of
the 98-patch times (0.93 / 10.52 / 64.57 s). The two sweeps are separate sessions of one day; the same-session measurement of
the wire is RAD-30b (four boots per drafter state in both orders: no speculation ×1.011–1.013, cold prefill ×0.841 /
×0.889 / ×0.934, DFlash2 cycle ×0.998–1.001), and this sweep repeats it on the shipped preset. The custom
all-reduce reads +3.0 to +3.5 % over RCCL in this single-order pair (FLINT-4b measured ×1.026 in both orders);
the RCCL boot carries the wire as well and moves less, ×1.003–1.015, a single order on both sides and recorded only.

The pool holds 1,044,688 full-attention tokens (571,159 with the drafter loaded, 1,050,610 on the RCCL boot). The
capability probe passes basic, tool call and thinking on all three boots. The request matrix passes 10 of 10 cases
on all three boots: its logit-bias case now judges the generation (no banned id, a non-empty generation), which is
the disposition of the 98-patch section. Per-card memory reads 28,702 MiB after boot and 29,311 MiB at the end of
the preset boot (28,784 and 29,373 MiB with the drafter). The DFlash2 rows are a single order; the preset stays
without a drafter.

Receipts: `flint-fp8/{decode,capabilities,route}-canonical-<arm>-2026-11-11-99p.json` for `nospec`, `nospec-rccl`
and `dflash2`, `prefill-canonical-nospec-2026-11-11-99p.json`. These are the README and results.json rows.

### CANON-VC: the canonical DSpark sweep with a verify count per run: the 58K cell's 53.7 tok/s is 18 verifies for 47 tokens at an unchanged 47.7 ms cycle, patch 131 off returns the 33-token text at 74.5 tok/s (2026-11-11)

The published DSpark row of the 99-patch sweep reads 53.6 tok/s at 58K against 74.5 before patch 131, on a different
text, and its receipt could not split a rate into cycle time and acceptance. `decode_ab.py` now sends
`return_spec_tokens_details` and records per run the server's verify count, the decode interval, the number of text
events, the median gap between them and a hash of the text. Four DSpark boots of the `qwen38` preset at 99 patches in
the order on / off / off / on, where off is `SGLANG_HIP_PREFILL_ATTN=off` (patch 131's prefill kernel), five greedy
runs per depth on an 80-token budget ([on 1](qwen38-27b-fp8/decode-canonical-dspark-on1-2026-11-11-99p-vc.json), [off 1](qwen38-27b-fp8/decode-canonical-dspark-off1-2026-11-11-99p-vc.json), [off 2](qwen38-27b-fp8/decode-canonical-dspark-off2-2026-11-11-99p-vc.json), [on 2](qwen38-27b-fp8/decode-canonical-dspark-on2-2026-11-11-99p-vc.json)).

The 58,483-token cell, both boots of each arm:

| Arm | Runs | Tokens | Verifies | Tokens per verify | Cycle, ms | tok/s |
|---|---|---|---|---|---|---|
| Patch 131 on | cold run | 46 | 12 | 3.83 | 48.00 / 47.93 | 78.10 / 78.23 |
| Patch 131 on | four cache-hit runs | 47 | 18 | 2.61 | 47.53–47.96 | 53.40–53.84 |
| Patch 131 off | all five | 33 | 9 | 3.67 | 47.55–48.03 | 73.85–75.14, one run 65.05 |

Cycle is the median gap between text events of a run; the boot medians are 47.74 / 47.66 ms on and 47.85 / 47.78 ms
off (×0.998 / ×0.998). The registered quantity, decode interval over verify count, reads 47.46–48.02 ms on the on
boots, 0.4–1.5 % under the RAD-10c gate's 48.2 ms on both continuations. So the cell's drop from 74.5 to 53.7 tok/s
is acceptance on a different text (2.61 against 3.67 tokens per verify), not cycle time, and the published row stands
for its continuation. Each arm repeats its texts to the hash on its second boot. The one 65.05 run has a single long
gap (its median gap is 47.91 ms).

The other depths do not depend on the kernel. At 24 / 7,331 / 197,326 input tokens all four boots return one text per
depth, cold and cache hit alike: 80 / 38 / 37 tokens in 29 / 10 / 11 verifies (2.76 / 3.80 / 3.36 tokens per verify),
cycle 44.7–44.8 / 45.5–45.6 / 54.1–54.2 ms on both arms (×0.996–×1.001), medians 60.9–61.0 / 81.3–81.5 / 60.5–60.6
tok/s. The on boots repeat the published sweep at ×1.000–×1.004 in all four cells on equal tokens. A run has one text
event more than verifies (the prefill's token), except the 33-token text with nine of each.

The 58K prompt has three greedy texts. With the kernel, the cold run and the cache-hit runs differ (46 and 47 tokens);
without it all five runs agree (33). The server log shows what a cache-hit run prefills: 51 new tokens after 58,432
cached, under the kernel's 257-row minimum, so those rows run the Triton extend kernel, while the cold run's rows ran
the HIP kernel; without patch 131 both run the Triton kernel. That the two kernels' rounding is what splits cold from
cache hit at this prompt is a reading: no arm isolated it (a minimum of one row would). R97-S records the text hashes
of this cell as one of its observables.

Capabilities pass 5 of 5 on the four boots. The on boots log the kernel's route line on both ranks with zero
declines, the off boots log none. Disposition: the receipt fields stay in `decode_ab.py` (`runs_verify_ct`,
`runs_decode_s`, `runs_pieces`, `runs_median_gap_ms`, `runs_text_sha`; a server without speculation records no
count), no regression item is registered, README rows are unchanged.

### R97-S — fp8 KV pool: the kernels round the softmax weights to e4m3 unscaled; confirmed on served Flint rows in 12 of 12 cells, 0.35–2.6 % of the attention output on a cached turn and up to 10 % on a prefill tail at 197K (2026-11-11)

Tail job 99-z: two bare Flint boots from a copy of the live tree plus the stage-dump hook, the preset (fp8 e4m3 pool,
judged) and the same launch with a BF16 pool (control). Per boot and per depth of 6,000 / 58,000 / 197,000 tokens of
repository code: flush, a cold request, the same ids plus 64 as a cached turn, flush, all ids again; greedy, one new
token. All 18 requests returned the planned prompt and cached counts, each turn and its flushed repeat return the same
token, and the two arms return the same four tokens. The 64-row turn took the split-KV route (route line on both ranks
of both arms); the cold and flushed tails (392–1,968 rows) ran the Triton extend kernel. q, k, v and the attention
output of the full-attention layers 0, 1, 25 and 48 were dumped for every prefill forward (280 files, 36.7 GiB per
arm). On the CPU the last 64 rows are recomputed in fp64 from the dumped inputs and the checkpoint's sink logits, in
the kernel's tile order, with the weights exact, cast to the pool dtype as the kernel casts them, or multiplied by 2^8
before the cast ([summary](profiling/r97s-dump-2026-11-11/summary.json),
[rows](profiling/r97s-dump-2026-11-11/summary.txt); driver, emulator and tests in the same directory).

The rule was fixed before the run ([spec](../experiments/21-fp8-pool-softmax-weight-rounding.md)): one cell per depth
and layer, both ranks pooled, relative L2 of the dumped cached turn against the reference; the floor F is the control
arm's distance between its dump and its own kernel-faithful emulation, never under 0.0061 %; confirmed when the
kernel-cast reference is within 2 F and exact weights are 5 F or more away.

| depth | layer | floor F | kernel-cast reference | exact-weight reference | BF16 pool, exact weights |
|---|---|---|---|---|---|
| 6,000 | 0 | 0.0061 % | 0.0027 % (0.4 F) | 0.36 % (59 F) | 0.057 % (9.3 F) |
| 6,000 | 1 | 0.0061 % | 0.0010 % (0.2 F) | 0.39 % (65 F) | 0.064 % (10.4 F) |
| 6,000 | 25 | 0.012 % | 0.0026 % (0.2 F) | 1.39 % (118 F) | 0.097 % (8.3 F) |
| 6,000 | 48 | 0.0061 % | 0.0008 % (0.1 F) | 0.39 % (64 F) | 0.037 % (6.0 F) |
| 58,000 | 0 | 0.011 % | 0.0019 % (0.2 F) | 0.84 % (78 F) | 0.054 % (5.0 F) |
| 58,000 | 1 | 0.015 % | 0.0018 % (0.1 F) | 0.90 % (60 F) | 0.068 % (4.5 F) |
| 58,000 | 25 | 0.017 % | 0.020 % (1.2 F) | 1.71 % (99 F) | 0.089 % (5.2 F) |
| 58,000 | 48 | 0.0087 % | 0.0026 % (0.3 F) | 0.81 % (92 F) | 0.069 % (7.9 F) |
| 197,000 | 0 | 0.025 % | 0.0029 % (0.1 F) | 1.56 % (62 F) | 0.057 % (2.3 F) |
| 197,000 | 1 | 0.024 % | 0.0039 % (0.2 F) | 1.80 % (75 F) | 0.057 % (2.4 F) |
| 197,000 | 25 | 0.023 % | 0.0057 % (0.2 F) | 2.21 % (94 F) | 0.089 % (3.8 F) |
| 197,000 | 48 | 0.020 % | 0.0008 % (0.0 F) | 1.60 % (80 F) | 0.030 % (1.5 F) |

Verdict `confirmed` in every cell. The kernel-cast reference meets the preset's turn at 0.04–1.2 F; exact weights
miss it by 59–118 F. The last column is the control's own distance from exact weights, the BF16 cast of the weights
on a BF16 pool: 0.03–0.10 %, 6–53 times smaller than on the fp8 pool.

What the cast costs is the distance between the kernel-cast and the exact-weight reference on the same dumped inputs
(larger of the two ranks), "scaled" is the same distance with the weights times 2^8 before the cast. The mass columns
are the share of a row's attention mass on pool weights under 2^-6 of the running maximum (e4m3 subnormals, one to
three bits) and under 2^-10 (rounded to zero: out of the numerator, still in the denominator):

| depth | layer | turn: mass in the subnormal band / dropped | turn: kernel cast, scaled | cold tail: mass, kernel cast, scaled | flushed tail: mass, kernel cast, scaled |
|---|---|---|---|---|---|
| 6,000 | 0 | 4.6 % / 0.08 % | 0.35 %, 0.22 % | 6.6 % / 0.14 %, 0.52 %, 0.28 % | 6.6 % / 0.17 %, 0.73 %, 0.29 % |
| 6,000 | 1 | 6.1 % / 0.29 % | 0.36 %, 0.27 % | 10.0 % / 0.67 %, 0.61 %, 0.23 % | 9.9 % / 0.68 %, 0.64 %, 0.23 % |
| 6,000 | 25 | 9.9 % / 1.70 % | 1.52 %, 0.48 % | 7.4 % / 2.22 %, 1.63 %, 0.096 % | 11.3 % / 4.28 %, 3.43 %, 0.26 % |
| 6,000 | 48 | 2.8 % / 0.18 % | 0.39 %, 0.25 % | 4.8 % / 0.47 %, 0.88 %, 0.31 % | 4.2 % / 0.40 %, 1.00 %, 0.19 % |
| 58,000 | 0 | 8.3 % / 0.25 % | 0.99 %, 0.19 % | 19.0 % / 0.92 %, 2.47 %, 0.38 % | 17.2 % / 0.91 %, 4.28 %, 0.40 % |
| 58,000 | 1 | 11.3 % / 1.24 % | 0.96 %, 0.21 % | 21.9 % / 4.07 %, 3.46 %, 0.30 % | 21.9 % / 4.21 %, 3.78 %, 0.32 % |
| 58,000 | 25 | 12.5 % / 2.88 % | 1.75 %, 0.36 % | 21.9 % / 7.02 %, 4.94 %, 0.37 % | 26.0 % / 11.75 %, 7.58 %, 0.47 % |
| 58,000 | 48 | 6.2 % / 0.78 % | 1.35 %, 0.22 % | 12.1 % / 2.72 %, 5.93 %, 0.17 % | 12.3 % / 2.89 %, 5.11 %, 0.28 % |
| 197,000 | 0 | 11.2 % / 0.38 % | 1.98 %, 0.20 % | 20.3 % / 0.88 %, 4.79 %, 0.37 % | 20.1 % / 1.10 %, 5.45 %, 0.36 % |
| 197,000 | 1 | 14.8 % / 2.24 % | 1.94 %, 0.16 % | 24.0 % / 5.48 %, 5.37 %, 0.24 % | 24.5 % / 5.84 %, 5.52 %, 0.27 % |
| 197,000 | 25 | 15.3 % / 3.77 % | 2.18 %, 0.38 % | 23.1 % / 9.36 %, 7.07 %, 0.28 % | 26.9 % / 14.35 %, 10.2 %, 0.34 % |
| 197,000 | 48 | 9.8 % / 1.89 % | 2.62 %, 0.12 % | 18.0 % / 5.68 %, 7.98 %, 0.25 % | 16.8 % / 5.56 %, 7.65 %, 0.22 % |

- Cached turn (split-KV stage 1): 0.35–1.5 % at 6K, 1.0–1.8 % at 58K, 1.9–2.6 % at 197K. With the 2^8 scale the same
  rows are 0.12–0.48 % from exact weights at every depth; that remainder is the three-bit rounding of the weights,
  which a scale does not change.
- Prefill tails (extend kernel, prefix loop): the emulation of the extend walk meets the dumped tails at
  0.002–0.017 %, so the same cast is in that kernel; it costs 0.5–3.4 % at 6K, 2.5–7.6 % at 58K and 4.8–10.2 % at
  197K, and 0.10–0.47 % would remain. On layer 25's flushed tail at 197K, 27 % of the mass is in the subnormal band
  and 14 % is dropped.
- The loss grows with depth because the mass moves into the tail: 2.8–9.9 % of the turn's mass is under 2^-6 at 6K,
  9.8–15.3 % at 197K.

Two readings the job adds without gating on them. Layer 0's output for the same 64 rows differs between the cached
turn and the flushed repeat by 1.0 / 2.9 / 3.2 % on the preset and by 0.07 % on the BF16 pool at each depth; how much
of the preset's is this cast and how much the fp8 pool read and the fp8 QK product (FLINT-7b) is not separated here.
And FLINT-7b's reference floor of 0.058 % / 0.093 % was the in-chunk BF16 cast of the weights: with it the extend
walk reproduces FLINT-7's cold rows exactly on rank 0 and at 7e-7 on rank 1
([self-test](profiling/r97s-dump-2026-11-11/selftest_flint7.txt)).

Scope. On gfx1201 these value products read the pool and cast the weights to its dtype. On a preset's path: the
extend prefix loop and split-KV stage 1 (both dumped here) and the grouped verify prefix stage of patch 125, which
runs the speculative verify pass of the qwen38 presets with stage 1's per-row arithmetic (read from source, not
dumped). On no preset's path: the tree-verify kernel (the opt-in `--spec` lane), the unified extend kernel
(deterministic mode) and the MLA verify and decode kernels. The lean decode kernel carries it too: it is never
selected with attention sinks (Flint) or at head dim 256 (qwen38); an eager GQA decode at head dim 128 or less
beyond 65,536 tokens can select it, and whether any preset does is not established. The grouped decode kernel that
serves both presets' decode forms the value product in BF16 from upcast values (patch 087): a plain decode step does
not carry the cast, a speculative cycle's verify pass does. The extend in-chunk loop casts to BF16. The HIP prefill
kernel of patch 131 (qwen38's cold prefill) is launched on its f16 value-product legs only and is not affected; the
lossy fp8 leg of that radiance kernel, which the backend never requests, keeps the weights grown by eight octaves
ahead of the cast, the scaling registered here as the fix. Every published sweep, needle grid and capability probe
of the fp8-pool presets was measured with the cast in place; what it does to generated text is not measured.

Disposition: `confirmed`, no preset change from this job. The fix is queue item R97-T: one default-off patch that
multiplies the weights by 2^8 before the cast and the product by 2^-8 in the three kernels on a preset's path, a
kernel-level test of each against the emulator's scaled variant, this dump repeated under the switch (it judges
stage 1 and the extend loop), then the serving A/B in both orders on Flint and qwen38 with the spec's ship and kill
bars (its accept probe is the serving read of the grouped verify stage). The other kernels keep the cast. The dumps
stay on disk until that repeat is read.

### R97-T kernel test — the 2^8 weight scale on an fp8 pool: each of the three patched kernels sits on the scaled reference at fp32 precision, switch off and BF16 pool bit-equal to the serving tree

The fix registered by R97-S, in a dev tree only (`/data/sgl-v0522-r97s`, edit script
`benchmarks/profiling/r97t-pv-scale-2026-11-11/kernel/apply_pv_scale.py`): under `SGLANG_RDNA4_FP8_PV_SCALE=1`
and on an fp8 pool, the extend prefix loop, split-KV stage 1 and the grouped verify prefix stage multiply the
softmax weights by 2^8 ahead of the e4m3 cast and the value product by 2^-8. The kernel test calls each kernel
directly on GPU 0, no server: six inputs (the R97-S dump's layers 0 and 25 on both ranks at 6,000 tokens, two
synthetic prefixes of 20,000 and 50,000 keys with 9–38 % of the weight mass in the e4m3 subnormal range and
0.5–8 % under 2^-10), fp8 and BF16 pool,
extend, split-KV and the grouped stage at 16 and 8 rows: 48 cells, each from the serving tree, from the patched
tree with the switch off and with it on, into a BF16 and an fp32 output buffer.

| Line | Result |
|---|---|
| switch off = serving tree, bit for bit, both buffers | 48 of 48 cells |
| BF16 pool under the switch = serving tree, bit for bit | 24 of 24 |
| fp8 pool under the switch moves | 24 of 24 |
| serving-tree kernels repeat the server's dumped rows bit for bit | 8 of 8 dump cells |
| serving tree to the kernel-cast reference (fp32 buffer, relative L2) | 1.2e-7 to 7.0e-5 |
| switch to the scaled reference | 1.2e-7 to 6.8e-5 |
| switch to the kernel-cast reference | 7.2e-4 to 3.2e-2, 49× or more the line above in every cell |
| distance to exact weights, switch over serving tree | ×0.06 to ×0.92, lower in 24 of 24 |

The first run applied the registered thresholds (within twice the serving tree's distance, never under 6.1e-5) to
the BF16 output against the BF16-rounded reference and read fail in 4 of 24 fp8 cells, all grouped-stage cells of
128 or 256 output vectors: 5 to 22 elements sat one to four BF16 steps off the rounded reference under the
switch, 1 to 21 in the same cell of the serving tree. The BF16 store turns an fp32-level deviation into single
steps on a handful of elements in both arms, and a cell that small crosses the floor on five of them. The
measurement moved to the fp32 buffer against the unrounded reference with the thresholds unchanged, written into
the checker before the judged run; there those four cells read 7.5e-7 to 6.0e-6 against references 2.4e-3 to
5.0e-3 apart, and the BF16 buffer equals the rounding of the fp32 buffer on every element. The first reading is
kept as run (`run1/`) and still reported by the checker.

Disposition: gate 1 of R97-T passed; no preset change, the serving tree is unpatched. The kernel test does not
judge served rows: the three-arm repeat of the R97-S dump and the serving A/B decide ship or kill.

### R97-T dump job — under the switch the served rows sit on the scaled reference in 12 of 12 cells; a cached turn's distance to exact weights falls to 0.2–0.5 %, a prefill tail's from up to 9.8 % to under 0.5 %

The R97-S dump job repeated from the tree the kernel test ran, three Flint boots
(`benchmarks/profiling/r97t-pv-scale-2026-11-11/dump/`): the preset under `SGLANG_RDNA4_FP8_PV_SCALE=1` (judged),
the preset with the switch unset, and a BF16 pool under the switch. The same nine requests per boot (6,064 /
58,064 / 197,064 ids: cold, cached turn of 64 rows, flushed repeat), the same layers (0, 1, 25, 48) and the same
fp64 emulation; F and the BF16 distance of each cell stay at their R97-S values, and the rule was in the judge
before the run. Identity per boot: the switch in the server environment and the backend's weight-scale line on
both ranks for the judged arm, no such line on the other two.

| Line | Result |
|---|---|
| switch off, R97-S rule (kernel-cast reference within 2 F, exact weights 5 F or more away) | confirmed in 12 of 12 cells; every dumped tensor equals the R97-S dump in 280 of 280 forward files |
| BF16 pool under the switch, distance to its own emulation | 2.7e-5 to 2.5e-4, the R97-S value in 12 of 12; every tensor equals the R97-S BF16 dump in 280 of 280 |
| switch on, cached turn, distance to the scaled reference | 6.2e-6 to 1.6e-4 = 0.07 to 0.67 F, within 2 F in 12 of 12 |
| switch on, cached turn, distance to the kernel-cast reference | 2.6e-3 to 1.9e-2 = 43 to 111 F |
| scaled reference closer to exact weights than the kernel-cast one, both ranks | 12 of 12 |
| cached turn, served rows to exact weights, off and on | 0.36–2.2 % and 0.23–0.46 % (×0.33–0.77 at 6K, ×0.23–0.35 at 58K, ×0.14–0.20 at 197K) |
| extend tails (64 rows over 4,096 / 57,344 / 196,608 keys, cold and flushed), distance to the scaled reference | 3.0e-5 to 2.3e-4, within 2 F in 24 of 24; largest 1.90 F at 6K layer 0, where the BF16 pool's own tail reads 1.87 F |
| extend tails, served rows to exact weights, off and on | 0.49–9.8 % and 0.14–0.45 % |
| switch on against off, same job | layer 0 inputs equal in 280 of 280 forward files, the attention output differs in 258 |
| first token of the nine requests | equal across the three arms and to R97-S |

What is left under the switch is e4m3's three-bit rounding of the weights: the scaled reference itself sits
1.4e-3 to 4.6e-3 from exact weights, where the BF16 pool's turn sits 3.0e-4 to 9.7e-4 from its own. Spec 21
keeps a BF16 value product out of scope unless the serving A/B shows a measurable tail.

Disposition: gates 2 and 3 of R97-T passed (dump identity, fix valid). No preset change, the serving tree is
unpatched and the switch is off by default. The dump job reads attention rows on Flint, not speed and not served
quality (the hook is on, timings are not read), and the grouped verify stage of qwen38 is covered by the kernel
test only: the serving A/B in both orders on Flint and qwen38 decides ship or kill.

### R97-T serving A/B — killed: under the 2^8 weight scale a DSpark cycle on qwen38 takes 2.9 % longer at 58K and 7.8 % longer at 197K, and no served quality row moves

Both arms booted from the candidate tree `/data/sgl-v0522-r97t` (the three patched kernels and the backend line,
content-pinned), `SGLANG_RDNA4_FP8_PV_SCALE` unset against `1`, `--random-seed 7`, two warm-up boots, then
off / on / on / off per config; the scale line was required on the treatment boots and refused on the control
boots. Judge and rule were fixed before the run (spec 21): floor x0.99 on gate rows in both orders, first-token
rows soft, speculative canonical rows recorded only. Receipts: `profiling/r97t-pv-scale-2026-11-11/serving/`.

| qwen38 (DSpark boots carry the quality probes) | control | switch on | ratio |
|---|---|---|---|
| cold prefill 7.3K / 58K / 197K, DSpark | 2.62 / 22.71 / 97.87 s | 2.62 / 22.73 / 97.85 s | x1.003 / x0.999 / x1.000 |
| DSpark cycle, 24 / 7.3K | 45.52 / 46.12 ms | 45.67 / 46.42 ms | x0.997 / x0.994 |
| **DSpark cycle, 58K** | 48.19 / 48.26 ms | 49.62 / 49.61 ms | **x0.972** |
| **DSpark cycle, 197K** | 54.44 / 54.49 ms | 58.72 / 58.71 ms | **x0.928** |
| first token of a cached turn at 58K, DSpark | 136.6 / 135.1 ms | 148.7 / 147.9 ms | x0.916 (soft) |
| first token of a cached turn at 58K, no speculation | 114.7 / 114.5 ms | 124.0 / 123.3 ms | x0.927 (soft) |
| no speculation, canonical 24 / 7.3K / 58K / 197K | 35.57 / 34.88 / 33.31 / 29.64 tok/s | 35.70 / 35.04 / 33.43 / 29.59 tok/s | x1.004 / x1.004 / x1.004 / x0.998 |
| no speculation, forced ladder, four depths | | | x0.998-0.999 |
| accept length, 96 paired greedy documents | 3.806 | 3.851 | x1.012 (95 % 0.996..1.029) |
| capabilities 5/5, route 10/10, needle 9/9 | all four boots | all four boots | equal |
| cache-hit consistency beyond the floor | 4/12 on both boots | 4/12 on both boots | equal |

| flint (no-speculation boots carry the quality probes) | control | switch on | ratio |
|---|---|---|---|
| cold prefill 7.3K / 58K / 197K, no speculation | 0.78 / 9.28 / 60.16 s | 0.78 / 9.28 / 60.46 s | x1.003 / x1.000 / x0.995 |
| no speculation, canonical and forced rows | | | x0.998-1.000 |
| DFlash2 cycle, four depths | | | x1.016 / x1.009 / x1.006 / x0.999 |
| first token at 24 tokens, DFlash2 | 74.6 / 74.3 ms | 76.0 / 75.9 ms | x0.98 (soft, left open) |
| accept length, 96 paired greedy documents | 2.808 | 2.829 | x1.008 (95 % 0.985..1.030) |
| capabilities 3/3, route 10/10, needle 11/12, cache-hit 6/12 | all four boots | all four boots | equal |

The qwen38 loss repeats to three digits in both orders (order spread 0.001) and grows with depth: +1.4 ms per
cycle at 58K, +4.2 ms at 197K, and +9 to +12 ms on the first token of a cached turn at 58K with or without a
drafter. One-row decode and cold prefill do not move: the cost shows where a few new rows attend over a deep
prefix (the cached turn's tail and the verify step). Flint's cycle time does not show it. The cause inside the
kernels was not isolated.

No served quality row moved on either preset: the accept intervals include 1.0, needle, route, capabilities and
cache-hit consistency are equal on every boot, and the one needle cell Flint misses (32768 at 0.9) is missed by
control and treatment alike. A single needle pass does not separate arms on Flint in any case (the 3090 rig
reads 15, 12 and 13 of 15 on repeats of one arm). The attention-row error the dump job removed (R97-S, gates 1
to 3) therefore has no measured effect in serving.

Disposition: `killed` by the registered rule (a gate-row speed loss over 1 % on one preset). Patch number 132 is
not used, the serving tree and the launcher are unchanged, the switch exists in no shipped file. Flint's open
first-token row is not re-measured: the queued open-rows job refuses to start on a qwen38 kill, and its driver,
judge and tests stay in the receipts directory as the pattern for a soft-row re-measure. A second attempt needs
both a quality row that moves under the fix and a kernel form whose multi-row cycle time holds at 197K.

### FLINT-1 — Flint-FP8 with DFlash2 on SWE-bench Lite through oh-my-pi: 180 of 300 (60.0 %), level with Qwopus (181) and qwen38 (174) on the same instances (2026-11-14)

The cell ran on the 100-patch tree with patch 132 (`edit` exempt from metadata-keys-last), in the official
per-instance images with no network and neutral cues, for 50 h 3 min with no server death and no GPU fault.

| | resolved | applied | empty | infra | wall timeouts |
|---|---:|---:|---:|---:|---:|
| Flint-FP8 DFlash2, oh-my-pi | 180 / 300 | 298 | 2 (`model_timeout`) | 0 | 14 |

Paired on the same 300 ids ([pairs](flint-fp8/swebench-omp-pairs-2026-11-14.json)): against qwen38 oh-my-pi
(174) 27 / 21 discordant, McNemar p = 0.47; against Qwopus (181) 18 / 19, p = 1.0. The three models are not
separable on this benchmark. The 43 instances rolled before patch 132 scored 28, and the same ids score 28 here
with one flip each way: fixing the key order of `edit` did not move the resolve rate on that subset. The sister
rig's Flint INT4 cell reads 186 / 300 on its own harness run, counts only.

Leak audit ([receipt](flint-fp8/swebench-omp-git-peek-2026-11-14.json)): 0 exposed, 0 history reads, 194 web
attempts blocked. The first pass flagged five sessions; every one was a failed fetch (exit 6, HTTP 000, a missing
output file) or a local script naming sympy's `Curl` class. `audit_git_peek.py` now treats those result shapes
as noise and matches `curl` / `wget` case-sensitively.

Session trace ([receipt](flint-fp8/swebench-omp-trace-2026-11-14.json)), 300 sessions and 20,588 turns:

| share of session time | decode | first token | tools |
|---|---:|---:|---:|
| | 85 % | 4 % | 11 % |

| prompt depth | < 16K | < 32K | < 64K | < 128K | ≥ 128K |
|---|---:|---:|---:|---:|---:|
| DFlash2 cycle, median ms | 40.8 | 41.0 | 43.4 | 47.5 | 53.1 |

Decode ran at 65.9 tok/s over 9.68 M output tokens; the prefix cache served 98.8 % of prompt tokens, with five
cold re-reads above 30K. Accept length falls from 2.88 to 2.62 with depth. A cycle costs 1.87 plain steps
(21.8 ms each) where the vendor engine reads about 1.3, and a plain step sits roughly 8× above the 2–3 ms
weight-bandwidth floor. Decode is where the lane's time goes, so the follow-ups are queued as FLINT-PLAIN-STEP,
FLINT-CYCLE-COST, FLINT-ADAPTIVE-DRAFT and FLINT-DEEP-VERIFY. 102 of 2,247 `edit` calls (4.5 %, 52 sessions) still
carry a filler `input` with the payload written into the intent field, in the correct key order: FLINT-EDIT-INTENT.

Scoring started 66 minutes late: the rollout flag `DOCKER=1` was inherited by `pull_hub_images.sh`, which used
`$DOCKER` as its docker command and retried 22 ids three times. The script now reads `DOCKER_BIN`.

## Evaluation methodology

### SWE-bench answer leakage through git history and the web (found 2026-09-18)

The v2 qwen38 bakeoff gave every scaffold a work tree cloned from the full upstream mirror and
unrestricted network. A session-store audit (`evals/swebench/audit_git_peek.py`) of the five complete
lanes found the agents reading the upstream fix on 45–61% of instances: future git history
(`git log --all`, `git show origin/main:…`) on 10–17% for opencode/omp, and web fetch/search of the
project's tracker, PRs and later releases on 40–47% on every lane. Exposed instances reproduce the
gold patch at ≥80% added-line overlap 71–81% of the time versus 37–46% for isolated ones (isolated
median overlap 0.50–0.67 — the model's own recall of these repositories, equal across lanes).
Disposition: v2 is scored and kept only as an exposure study
(`benchmarks/quality/swebench-leak-audit-qwen38-v2.json`); the matrix restarted as v3 on 2026-09-18
with fetch-by-sha work trees and a no-network bubblewrap sandbox per scaffold (`sandbox.sh`), which
the pilot showed all seven scaffolds tolerate. The scoring phase of `run_model_cycle.sh` was found
never to have run (sister-rig CLI against our `score_docker.py`) and was replaced by `score_cells.sh`.
Details: `evals/swebench/FP8_BAKEOFF_SETUP.md` → Answer leakage and isolation.

### LAB-Bench think-budget artifact on thinking models (fixed 2026-08-30; cells re-measured 2026-11-02)

`eval_and_chart.py` scores the last standalone capital letter in `message.content` under a
1024-token multiple-choice budget. Heavy thinkers spend the entire budget inside `<think>` on hard
LAB-Bench items (driver-exact probe on Qwen3.8: `finish_reason=length`, 15,063 reasoning chars,
empty content), so every such item scores 0 regardless of knowledge. Qwen3.8-27B-FP8 measured
0.051 under think mode and **0.423** with `--mc-no-think`
(`chat_template_kwargs: {"enable_thinking": false}`), the fleet's best LAB-Bench. Non-thinking
peers (Coder-30B 0.383, Devstral 0.257) always answered directly, so no-think is the
apples-to-apples condition and their cells are unaffected. Results JSONs record the condition in
`mc_mode`. The MC budget matches the 3090 sister repo, so the same artifact applies there.

The suppressed Qwen3.5 and Gemma 4 cells were re-measured under `--mc-no-think` (`*-nothink.json`
receipts in `quality/`; MMLU 200 samples, LAB-Bench 50 per benchmark, needle 1K–64K):

| Model (preset) | LAB-Bench think → no-think | MMLU think → no-think | HumanEval raw completion → chat | Needle |
|---|---:|---:|---:|---:|
| Qwen3.5-27B AWQ (`qwen35`) | 0.029 → **0.405** | 0.193 → 0.906 | 0.967 → 1.000 | 1/4 |
| Qwen3.5-28B-A3B-REAP AWQ (`qwen35-moe`) | 0.000 → **0.363** | — → 0.836 | 0.900 → — | 4/4 |
| Gemma 4 31B AWQ (`gemma4-31b`) | 0.086 → **0.405** | 0.912 → 0.906 | 0.000 → **1.000** | 4/4 |
| Gemma 4 26B-A4B AWQ (`gemma4`) | 0.034 → **0.327** | 0.772 → 0.819 | 0.000 → **0.967** | 4/4 |

The Needle column was measured with the capped filler described in the next section: every row was a prompt
of at most about 2K tokens, so it is not a depth result.

Qwen3.8-27B-FP8 (0.423) stays the fleet's best LAB-Bench; Qwen3.5-27B and Gemma 4 31B tie at 0.405 with
better MMLU (0.906). The Qwen3.5-27B MMLU 0.193 and HumanEval 0.700 think-mode cells were the same budget
artifact (thinking consumed the 1,024-token MC budget; the 4,096-token code budget partly).

**HumanEval raw-completion artifact (Gemma 4).** The HumanEval runner drove `/v1/completions` with the bare
function stub, i.e. no chat template. Instruct-only checkpoints degenerate there: Gemma 4 31B answers the
stub with repeated docstring quotes to the token cap (0/30), while the same problem through
`/v1/chat/completions` returns a correct fenced solution. `--humaneval-chat` (2026-11-02) runs HumanEval
through the chat template with code-fence extraction and records `he_mode` (the displaced raw-completion
cell is kept as `humaneval_completion`). Re-run: Gemma 4 31B **30/30**, Gemma 4 26B-A4B **29/30**; the
Qwen3.5-27B control moved 29/30 → 30/30, so the chat condition is at most one problem easier on a model
that does not degenerate. The quality chart labels chat-condition files `[HE chat]`; every other
HumanEval bar is still the raw-completion condition, so compare HumanEval within a condition only.

### Quality eval: capped needle rows and a per-process option order (2026-12-10)

Two defects in `scripts/eval/eval_and_chart.py` that every quality cell above passed through:

- **Needle rows were not depth rows.** The filler was a fixed 4,500 characters, so every row past about 2.3K was
  the same prompt of about 2K tokens (reported by the M4 rig, issue #59). The filler now repeats per length (the
  65,536 row is a prompt of about 58K tokens) and each row records `prompt_tokens`, `completion_tokens` and
  `finish_reason`; a refused request records its reason and is not written as a miss by `--needle-only`, which
  re-measures the needle section of an existing file and leaves its other cells as measured. The twelve result
  files measured before the fix carry `haystack: capped`, and the chart reads such a section as not measured.
  Six of the twelve belong to superseded models and the four Gemma 4 files were measured on AWQ checkpoints
  that are no longer on disk, so those ten sections stay marked.
  Re-measured on the four builds on disk (2026-12-11), rows of 1K, 4K, 16K and 64K, the last a prompt of 58.3K
  tokens: Qwen3.8-27B-FP8, Qwopus3.8-27B-Coder-Flash-FP8, Gemma 4 31B FP8 and Gemma 4 26B-A4B FP8 each find 4 of 4,
  with thinking left to the template and with thinking off (`needle_thinking_off` in each file). The two Gemma 4
  FP8 files are new (`Gemma4-31B-FP8.json`: MMLU 0.918, HumanEval chat 30/30, LAB-Bench 0.405;
  `Gemma4-26B-FP8.json`: 0.883, 30/30, 0.321), measured with the repeatable option order.
- **LAB-Bench option order changed with every run.** The options were shuffled with
  `random.seed(hash(question))`, and Python salts string hashes per process, so each eval run asked each question
  with its own option order (the MMLU subject order moved the same way, without changing which rows were asked).
  The order now comes from a CRC of the question text and repeats in every process. An endpoint that answers
  "A" to every question scored 25.5 % and 21.6 % in two runs of the old code and 23.1 % twice with the fix.
  Every LAB-Bench cell above is one draw of that order; the spread it adds between two runs of a real model
  was not measured.

Contract tests: `tests/test_eval_needle_and_repeatability.py` (14 cases, offline).

### Post-save processor files are a quantization ship gate (2026-10-25)

Two multimodal AWQ ships reached serving without `preprocessor_config.json` / `video_preprocessor_config.json`
(the quantizer saved weights and tokenizer, not the processor), so image and video probes failed on an otherwise
healthy checkpoint. `scripts/quantize/processor_gate.py` now runs after every save in the nine quantize/convert
scripts: the expected set is derived from the BF16 base (`processor_config.json` for Gemma-style bases), each
file must parse as a JSON object, and a miss exits 65 before the ship is reported. Eleven contract tests in
`scripts/test/test_processor_gate.py`.

### Legacy `sglang.bench_serving` benchmark directories purged (2026-10-25)

`sglang.bench_serving --dataset-name random` drew each prompt's length uniform in `[1, N]` (the
`--random-range-ratio 0.0` default), so every pre-July "depth" row measured about half its label
([bench-serving-audit-2026-07-14.md](bench-serving-audit-2026-07-14.md)). Disposition under
[`experiments/08`](../experiments/08-bench-dir-hygiene-purge-or-remeasure.md), Option B: eleven
depth-suspect directories whose models already have `decode_ab` curves or were dead twin layouts were
removed from the tree, plus the North-Mini `v0513-resweep-results.json` rider (2026-06-16, 65.1 →
41.3 tok/s to a nominal 262K). Legacy values recorded here before deletion (`sglang.bench_serving`,
decode tok/s at nominal 128 / 16K / 64K / 128K / 256K input): `devstral-24b-awq-131k` 27.7 / 26.2 /
15.8 / 9.7 / — (2026-04-18); `gemma4-26b-awq` 30.2 flat to 4K (2026-04-11, forced-routing GPTQ);
`qwen35-27b-awq` and `-256k` 26.1 / 23.7, 26.0 / 22.6 to 16K (2026-04-12/18); `qwen35-35b-moe-256k`
14.4 / 14.4 / 14.7 / 15.3 / 12.4; `qwen36-35b-moe-256k` 15.5 / 15.4 / 12.5 / 14.6 / 13.3 (2026-04-18);
`qwen3.6-35b-a3b-awq-v2-fixed` and `-256k` 21.7 / 21.9 / 21.3 / 20.8 / — and 21.0 / 21.8 / 20.6 /
20.9 / 16.1 (2026-04-28); `qwen3.6-35b-moe-awq-native` 21.6 / 20.7 / 21.2 / 20.6 / — (2026-04-24);
`qwen3.6-ream-a3b-awq-256k` 21.4 / 21.9 / 21.6 / 20.9 / 16.1 and `qwen3.6-vl-reap-26b-a3b-awq-256k`
21.3 / 21.5 / 21.4 / 20.7 / 16.1 (2026-04-28). The flat-to-256K curves are the half-depth artifact,
not a property of the models. `benchmarks/gemma-4-26b-awq/` and `benchmarks/qwen3.5-27b-awq/` gained
performance cards so the live `decode_ab` data outranks the deleted twins in a doc grep, and the
untracked root `sglang*_0*.jsonl` driver output moved to `benchmarks/raw/`. Option B's GPU half was
dropped on 2026-11-01 (user decision: AWQ ships are not an optimisation target on this rig; FP8 is):
`qwen3.6-ream-a3b-awq/` and `qwen3.6-vl-reap-26b-a3b-awq/` were purged without a re-measure, so no
tracked `results.json` carries the `sglang.bench_serving` method. R97-H is closed.

## SGLang v0.5.23 rebase: parity with v0.5.22 (promoted 2026-11-15)

99 patches (063 upstreamed). Interleaved `new old old new` boots on eight presets: decode within 1 % at
every depth (qwen38 DSpark 65.3 vs 65.5 tok/s at 176K, no speculation 30.2 vs 30.3; Flint DFlash2 50.6 vs
50.9; Laguna 55.5 vs 55.3; North-Mini 55.9 vs 56.1; nemotron-omni 80.6 vs 80.9), greedy accept length
identical (qwen38 3.695, Flint 2.970), qwen38 cold prefill 2,08x tok/s at 176K on both, needle 6/6 on four
boots. Tables and setup traps: [`patches/v0523-rebase-2026-11-15.md`](../patches/v0523-rebase-2026-11-15.md);
fleet receipts for both versions: [`rebase-v0523/`](rebase-v0523/).

- **Flint needed a source fix** (folded into 105): v0.5.23 resolves a `TopK`'s output format from the experts
  that own it, and `FlintSparseMoeBlock` replaces the bound one. CPU gates did not see it; graph capture did.
- **Flint at 190K loops on filler, not on text.** Greedy think-off filler needle 0/3 at 190K on both versions
  (3/3 at 58K); sampled filler 1/6; natural-text haystack with default sampling 16/18 over 58K / 131K / 190K
  and 6/6 at 190K ([natural](quality/flint-natural-v0523.json) ·
  [filler](quality/flint-filler-sampled-v0523.json)). The fleet deep probe uses filler and reads truncated
  for Flint on both versions.
- **gemma4-31b image input fails on both versions** (vision and video probes on v0.5.22, video on v0.5.23
  with a wrong description behind a keyword pass): a defect that predates the rebase.
- The thinking probe fails on qwen3vl-32b and coder-reap-25b on both versions.
- Not measured: patch 129's all-reduce cap against upstream's chunked deterministic all-reduce; a Quark MXFP4
  boot for 117.

## Inkling-2-Mini: concurrency scaling of the decode step (patch 136, 2026-11-22)

The Triton decode path read every routed expert once per token and ran one projection GEMV per token, so the
step grew from 14 ms at one request to 33 ms at eight. Patch 136 groups the routed rows by expert in a native
HIP kernel (each selected expert read once, at about 550 GB/s against a measured 564 GB/s streaming read) and
serves the attention projections of a batch in one pass over the weight. Fixed 300-token decodes, `inkling2`
preset, decode graphs up to batch 8, arms booted `new old old new`
([receipt](inkling2/concurrency-hip-kernels-ab.txt)):

| Concurrent requests | Triton tok/s | Patch 136 tok/s | Ratio | Per request |
|---|---|---|---|---|
| 1 | 69.6 | 71.5 | 1.03 | 71.5 |
| 2 | 114.0 | 126.6 | 1.11 | 63.3 |
| 4 | 171.5 | 212.0 | 1.24 | 53.0 |
| 8 | 242.6 | 345.6 | 1.42 | 43.2 |

- Parts at eight requests: NVFP4 experts 242 to 305, MXFP8 experts (4 of 24 layers) 327 to 345 with the
  projections, projections alone 305 to 327.
- Per layer visit and rank, distinct experts: 64 / 193 / 470 us (Triton) against 55 / 157 / 236 us at
  1 / 4 / 8 tokens; with 16 experts shared by 8 tokens 184 against 103 us.
- The kernel is bandwidth-bound: load latency, not arithmetic, set the first versions (a wave must issue 128
  bytes of every row per round of loads). The remaining growth with batch size is the read of distinct
  experts (about 2.2 MB per expert, rank and layer visit).
- Numerics: within FP32 summation order and BF16 ties of the Triton path (relative 1e-7 to 2e-4 on real
  layers); capability validator unchanged (video is not a capability of this checkpoint).
- Thresholds alone did not help: `SGLANG_INKLING2_GEMV_MAX_TOKENS` 2 and 8 were slower at 4 and 8 requests.

## Inkling-2-Mini: decode launch fusion (patch 137, 2026-11-24)

A profile of the decode step after patch 136 put the weight-reading kernels at the bandwidth floor and the
rest in kernel launches: about 2.8 us each, over 48 layer visits per token. Patch 137 removes launches in three
places, each bit-identical to the path it replaces. `inkling2` preset, 300-token decodes, best of three, live
tree, arms booted `off on on off` ([receipt](inkling2/decode-launch-fusion-ab.txt)):

| Concurrent requests | Off tok/s | Patch 137 tok/s | Ratio |
|---|---|---|---|
| 1 | 74.6 / 75.0 | 79.2 / 79.3 | 1.06 |
| 2 | 130.8 / 129.3 | 136.0 / 136.0 | 1.05 |
| 4 | 219.9 / 218.7 | 229.5 / 229.1 | 1.05 |
| 8 | 354.5 / 355.1 | 366.8 / 368.2 | 1.04 |

- Parts at one request: convolution tail (short convolution, cache update, residual add in one launch) 74.6 to
  76.6; message gates writing k, v, q order without `torch.stack` 77.4; k / v convolutions with the k clamp and
  v RMS norm in one launch 79.3.
- Identity: the three greedy 400-token texts hash the same in all four boots; an in-server compare on an eager
  server found 0 differing elements in 72,000 k / v calls per rank; the capability validator is unchanged
  (video is not a capability of this checkpoint).
- The compiled norm helper's summation order follows its tile. A flat `[HEAD]` Triton tile differed by one BF16
  ulp on 1 to 4 elements in about 0.2 % of calls, which changed the greedy text of all three prompts; a
  `[1, HEAD]` tile on one warp with `sqrt_rn` and reciprocal-then-threshold reproduces it. An offline compare
  against a locally compiled helper is not a reference, because its tile depends on the first shape it sees.
- Dropped: the gate output folded into the output-projection GEMV (bit-identical, 79.25 against 79.55 tok/s at
  one request, no change at eight); the expert weighted sum was already one launch.

## Inkling-2-Mini: many cached sessions need a larger sliding-window pool (production flags, 2026-11-25)

With the model defaults a session kept its cache only while it ran alone: 16 round-robin sessions of 28K tokens at
8 concurrent reused the shared 1,984-token system prompt and nothing else (hit rate 0.07 to 0.08, follow-up TTFT
112 to 123 s). An instrumented run (48 sessions of 7.2K) showed the sliding-window KV pool saturated at 53 to 61K of
its 65,634 tokens while the full pool sat at 200 to 240K of 656,343: the model override sets
`swa_full_tokens_ratio` 0.1, a cached session holds about 3,000 window tokens (tree nodes are as large as a
4,096-token prefill chunk), so about 10 to 20 sessions stay warm whatever their length.

| 8 concurrent, round-robin | default | `--swa-full-tokens-ratio 0.25 --strip-thinking-cache` |
|---|---|---|
| 48 sessions of 7.2K, follow-up TTFT | 23.8 to 27.1 s, 1,984 cached | **1.82 s**, full prefix cached (cold 20.7 s) |
| 12 sessions of 28K, follow-up TTFT | system prompt only at 16 sessions | **5.4 to 5.5 s**, 28.0 to 30.4K cached (cold 106 s) |
| 8 sessions of 54K, follow-up TTFT | not run | 5.3 to 6.2 s median, 19.1 s worst, full pool at 0.98 (cold 225 s) |

- Pools per rank become 437,562 full and 109,390 window tokens; about 440K warm tokens is the ceiling (16 sessions
  of 28K oversubscribe it: hit rate 0.61, follow-up TTFT 16.5 to 18.7 s).
- `--strip-thinking-cache` caches the prompt prefix only. Clients do not echo reasoning, so cached output never
  matches again; alone it restored serial revisits (16 of 16) and changed nothing under the pool limit.
- Decode is unchanged (78.9 tok/s at one request, 364.2 at eight); capabilities 4 of 5 (no video in the checkpoint).
- Dropped: `--mamba-max-states-per-path 16` (same hit rate and TTFT with and without, conv-state pool at 0.03).
- Left as is: a turn whose output crosses a 256-token track boundary donates no conv-state checkpoint, so the next
  turn recomputes a few hundred tokens. Cold prefill is shared at about 2,000 tok/s (8 cold 28K sessions wait 106 s).
- Receipt: [`inkling2/multi-session-cache-2026-11-25.json`](inkling2/multi-session-cache-2026-11-25.json). The
  flags live in the production start script, not in the single-user `inkling2` preset.

## Inkling-2-Mini on SWE-bench Lite through oh-my-pi: 179 of 300 (59.7 %), level with Qwopus, Flint and qwen38 at 0.4 to 0.7 of their session time (2026-11-24)

The cell ran on the `inkling2` preset (vendor NVFP4 / MXFP8 experts, no speculation) in the official per-instance
images with no network and neutral cues, one request at a time. Instances 1 to 11 ran on patches 133-135, the
rest on the 103-patch tree with patch 136. One server death: card 03:00.0 stopped answering its scheduler
(`MES failed to respond`, driver mode-1 reset, VRAM lost) at instance 222; the cycle relaunched the server and
resumed with no prediction lost and both cards on the bus.

| | resolved | applied | empty | infra | wall timeouts |
|---|---:|---:|---:|---:|---:|
| Inkling-2-Mini, oh-my-pi | 179 / 300 | 299 | 1 (`model_silent`) | 0 | 10, all with a patch |

Paired on the same 300 ids ([pairs](inkling2/swebench-omp-pairs-2026-11-24.json)): against qwen38 (174)
22 / 17 discordant, McNemar p = 0.52; against Qwopus (181) 17 / 19, p = 0.87; against Flint DFlash2 (180)
16 / 17, p = 1.0. The four models are not separable on this benchmark.

| oh-my-pi lane | resolved | mean session | median | walls | rollout total |
|---|---:|---:|---:|---:|---:|
| Inkling-2-Mini | 179 | 6.9 min | 254 s | 10 | 34.7 h |
| Flint-FP8 DFlash2 | 180 | 9.7 min | 461 s | 16 | 48.6 h |
| Qwopus3.8-27B | 181 | 12.8 min | 626 s | 43 | 64.1 h |
| Qwen3.8-27B-FP8 | 174 | 17.6 min | 1,012 s | 78 | 87.8 h |

![Resolve rate and session time of the four oh-my-pi lanes](inkling2/swebench_omp_rate_vs_time.png)

Leak audit ([receipt](inkling2/swebench-omp-git-peek-2026-11-24.json)): 0 history reads, 160 web attempts
blocked. The one row the audit marks exposed (`sympy__sympy-17022`) is a `curl -s` of upstream
`codeprinter.py` piped into `grep`; the tool result holds only the local module path, so nothing was fetched.
`audit_benchmark_recall.py` reads opencode sessions only and was not run. The lane used one of the server's
eight slots; `run_rollouts.py --shard K/N` exists for a parallel lane and was not used, to keep the wall budget
per instance equal to the other cells. `aggregate_bakeoff.py` now keeps a cell's own harness line and an
unchanged cell's timestamp on re-aggregation.

![Decode throughput at 1 to 8 requests, patch 136 against the Triton paths](inkling2/concurrency_hip_kernels.png)

## Inkling-2-Mini: 32 slots for wide agent fan-out (patches 138 and 139, 2026-11-27)

A single user who fans out 24 agents against the 8-slot server queues two thirds of them: on a recorded
24-agent, 12-turn session replayed against the server, a follow-up turn waited a median 35.7 s for its first
token. Two kernel changes make 32 slots worth serving.

- **Patch 138, expert GEMM tile policy (prefill).** The Triton expert GEMM used a 128-wide K tile and four warps
  at every row-block size. A sweep at 17 to 4096 tokens picks a 64-wide K tile and eight warps once a program
  holds more than one 16-row block. Eight 1000-word prompts in one batch prefill in 3.2 s against 4.55 s
  (1.43 times faster), arms `live dev dev live`, greedy texts identical
  ([receipt](inkling2/expert-gemm-tile-policy-ab.txt)).
- **Patch 139, HIP kernels up to 32 tokens (decode).** The per-expert kernel and the multi-row projection GEMM of
  patch 136 stopped at 16 tokens, so 20 to 32 concurrent requests fell back to the Triton paths and decoded
  slower than 16. An expert now gets a second run past sixteen routed rows
  ([receipt](inkling2/decode-32-requests-hip-kernels-ab.txt), arms in both orders):

| Concurrent requests | 1 | 8 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|
| Patch 137 tree, tok/s | 79 | 365 | 565 | 381 | 490 | 577 |
| Patches 138 + 139, tok/s | 79 | 367 | 568 | 546 | 695 | 813 |

The recorded fan-out, replayed ([8 slots](inkling2/fanout-replay-8-slots-baseline.txt),
[32 slots](inkling2/fanout-replay-32-slots-thinking-cache-ab.txt)):

| Server | Wall s | Output tok/s | Follow-up TTFT p50 / p90 s |
|---|---|---|---|
| 8 slots, patch 137 tree | 737 | 176 | 35.7 / 43.7 |
| 32 slots, patches 138 + 139, thinking stripped from the cache | 601, 603 | 215 | 0.7 / 1.1 |
| 32 slots, patches 138 + 139, thinking kept in the cache | 626, 622 | 207 | 0.7 / 1.4 |

`--strip-thinking-cache` stays on. The split between the full and the sliding-window pool is speed-neutral while
neither pool fills ([receipt](inkling2/fanout-replay-pool-split-ab.txt): ratio 0.25 walls 803 and 795 s with the
full pool at 0.91, ratio 0.125 walls 794 and 814 s with the pools at 0.65 and 0.55, a smaller conv-state pool
795 s). Ratio 0.25 stays the default because many short sessions lose their cache below it; a fan-out of long
sessions that fills the full pool is the case for 0.125. Pool capacity, 437,562 full tokens at ratio 0.25, is the
limit on fan-out width: 24 agents at 35K to 55K tokens each peak at 0.45 to 0.91 of it.

## Wide fan-out eval: slots and cache reuse decide the ranking that SWE-bench leaves level (2026-11-27)

SWE-bench Lite on oh-my-pi puts Inkling-2-Mini, Qwopus, Flint-FP8 and Qwen3.8-27B-FP8 inside noise of each other
(58.0 to 60.3 %), one session at a time. The fan-out eval ([`evals/fanout`](../evals/fanout/README.md)) asks the
other question: one oh-my-pi `workflowz` session, one subagent per module over 24 single-bug Python modules,
all in parallel, a hidden behaviour check per module, a 30-minute wall, sandboxed with no network
([receipts](quality/), `fanout-*.json`):

![Wide fan-out: modules resolved and session wall per model and setting](fanout_wide_agents.png)

| Model and settings | Runs | Resolved of 24 | Wall min | Half resolved min | Output tok/s | Cache hit | Follow-up TTFT p50 / p90 s |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Inkling-2-Mini, 32 slots, window ratio 0.125 | 2 | 24 / 24 | 12.3 (9.2 to 15.5) | 4.5 | 188 | 0.94 | 0.3 / 1.6 |
| Inkling-2-Mini, 32 slots, window ratio 0.25 | 2 | 24 / 24 | 16.7 (15.2 to 18.2) | 4.4 | 182 | 0.94 | 0.4 / 1.8 |
| Qwen3.8-27B-FP8 DSpark, 1 slot | 2 | 19 / 22 | 30.0 (wall) | 20.1 | 70 | 0.57 (one run) | 214 / 534 |
| Qwopus3.8-27B FP8 DSpark, 1 slot | 1 | 17 | 30.0 (wall) | 23.3 | 72 | 0.45 | 218 / 704 |
| Flint-FP8, 8 slots, decode graphs to 8 | 1 | 11 | 30.0 (wall) | none | 150 | not reported | 110 / 215 |
| Flint-FP8, 8 slots (preset as shipped) | 1 | 1 | 30.0 (wall) | none | 75 | not reported | 47 / 559 |

- **Inkling-2-Mini at 32 slots is the wide fan-out recommendation.** It is the only server that finishes: all
  24 modules in 9 to 18 minutes, half of them inside 5, with a follow-up turn reaching its first token in under
  half a second at the median. The four runs span 553 to 1,090 s of wall on sampling alone, so the two window
  ratios are not separated by this eval; 0.25 stays the default.
- **The 1-slot DSpark presets are correct and queue-bound.** Qwen3.8 and Qwopus fix what they reach (one edited
  module per run failed its check, each an indentation error), and the 24 agents wait a median 3.6 minutes per
  follow-up turn behind one slot. Their single-user depth ranking is unchanged; they are the wrong server for a
  wide fan-out.
- **Flint as shipped cannot serve a fan-out.** The preset captures decode graphs for one request, so eight
  running requests share about 110 tok/s, and the hybrid cache hits only at chunk boundaries, so most turns
  prefill again. `EXTRA_ARGS="--cuda-graph-max-bs-decode 8"` doubles the output rate and takes it from 1 to 11
  modules; it still ends at the wall.
- **A hosting error found by the eval.** oh-my-pi keys the Qwen thinking flags on "qwen" in the model id; under
  the Qwopus id it sent OpenAI effort names that the served template refuses (49 of 186 requests returned HTTP
  400 and were resent without the parameter; that run read 12 and is not published). The harness now probes the
  server and declares the Qwen thinking format, and the clean run is the row above.
- One run does not rank two close settings: repeat a label before reading a difference in wall time.

## Fan-out on one feature: oh-my-pi keeps a coupled change in one session (2026-11-27)

Two tasks on [simple-llm-router](https://github.com/mattbucci/simple-llm-router) at `aa285b9`, Inkling-2-Mini at
32 slots and window ratio 0.25 ([`evals/fanout`](../evals/fanout/README.md), receipts `fanout-router-*.json` and
`fanout-shared-*.json`):

| Task | Agents at once | Result | Wall | Context per conversation | Prompt tokens | Cache hit | Peak full pool |
|---|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 24 copies of the repo, one token counter each, prescriptive fan-out prompt | 24 | 0 of 24 copies | 60 min (wall) | up to 75K | 18.0M | 0.58 | 0.98 |
| the same, `task.maxConcurrency` 12 | 12 | 16 of 24 copies | 90 min (wall) | up to 64K | 37.0M | 0.70 | 0.98 |
| one repo, plain `workflowz` prompt with a five-part token-accounting spec | 1 (0 subagents) | 24 of 24 checks, 2 runs | 23 and 26 min | 189K and 197K | 19.9M and 16.7M | 0.99 | n/a |

- **The plain prompt never fanned out.** The workflowz notice tells the orchestrator to scout inline first and to
  handle a single edit directly. Across three runs at width 24 (one pilot under an earlier spec wording) the model read the
  code, judged the feature one coupled change, and built, tested and smoke-ran it alone. One long session is the
  cheap case for this server: one cache prefix, a 0.99 hit rate, about 50 tok/s.
- **Independent deep sessions exhaust the pool.** Each copy grows to about 60K tokens, so 24 of them need about
  three times the 437K-token full pool at ratio 0.25. The pool fills about ten minutes in and the hit rate falls
  from 0.92 to 0.32. Halving the width finished 16 copies, so width trades total time against cache thrash.
- `task.maxConcurrency` only caps agents the orchestrator chooses to start, so a width sweep needs a task the
  orchestrator decomposes; the shared spec is not one.

Three ways to ask for the same feature, width 24, two runs each, all on the server before patch 140
(receipts `fanout-shared-*.json`; `chart_fanout.py --shared`):

| Prompt | Checks passed | Wall min | Subagents | Largest conversation | Prompt tokens | Cache hit |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `workflowz` + spec | 24, 24 | 23, 26 | 0, 0 | 189K, 197K | 19.9M, 16.7M | 0.99 |
| `orchestrate` + spec | 24, 24 | 25, 14 | 4, 1 | 106K, 137K | 10.1M, 5.6M | 0.97 |
| `workflowz` + spec + explicit plan (4 scouts, 5 file-disjoint builders, 3 reviewers) | 17, 24 | 46, 43 | 12, 12 | 223K, 191K | 28.3M, 27.5M | 0.97 |

- **`orchestrate` forces the fan-out.** oh-my-pi's built-in keyword tells the orchestrator to dispatch disjoint
  edits as parallel subagents rather than do the work itself. It used the fewest prompt tokens and the smallest
  orchestrator context of the three.
- **The explicit plan costs the most.** Twelve subagents return their evidence to the orchestrator, whose context
  grows past 190K; the session takes 45 minutes against about 25, at 1.4 to 5 times the prompt tokens.
- **The 17 is a hosting error, fixed by patch 140.** At 223K oh-my-pi compacted the orchestrator with its handoff
  prompt under `tool_choice: "none"`. The server dropped the tools from the template, Inkling called a tool anyway,
  and the raw `<|content_invoke_tool_json|>` markup came back as the summary. The orchestrator lost the spec,
  invented an instruction to drop the `/metrics` counter, and deleted a working implementation.

Width sweep on the explicit-plan prompt, on the patch 140 server, two runs per width in opposite orders (24, 6,
3 then 3, 6, 24; receipts `fanout-shared-plan140-*.json`):

![Shared checkout: checks passed and wall per prompt and width](fanout_shared_width.png)

| `task.maxConcurrency` | Checks passed | Wall min | Subagents | Max in flight | Largest conversation | Prompt tokens | Compactions |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 24 | 24, 24 | 32, 30 | 12, 12 | 11, 11 | 134K, 154K | 16.8M, 13.8M | 0 |
| 6 | 24, 24 | 30, 39 | 12, 12 | 11, 10 | 170K, 177K | 20.0M, 25.8M | 0 |
| 3 | 24, 24 | 37, 27 | 9, 10 | 7, 7 | 203K, 146K | 24.2M, 19.9M | 0 |

- **Width does not change quality or wall on this task.** Every run passes 24 of 24. Walls spread 27 to 39
  minutes within a width and overlap across widths.
- **Width 6 runs the plan as written.** No phase has more than five agents, so 6 and 24 start the same twelve
  subagents; the orchestrator launches the builders before the last scouts report, so up to 11 run at once.
- **Width 3 rewrites the plan.** The orchestrator merges it to three scouts and three builders (once a second
  round of three builders); fewer agents carry more each and report more back to the orchestrator.
- Width 24 used the fewest prompt tokens in both orders (13.8M to 16.8M against 19.9M to 25.8M). The patch 140
  runs finish in 27 to 39 minutes against 43 and 46 before it, but none of them compacted, so the gap cannot be
  credited to the patch.

Code and test quality by agent count, from the final trees ([receipt](quality/fanout-shared-test-strength.json);
mutation score = share of planted one-operator bugs in the run's own new Go code that its tests catch,
[`mutation_score.py`](../evals/fanout/mutation_score.py), sort comparators excluded as equivalent):

| Subagents | Runs | Hidden checks | Product lines added | Test lines added | Test functions | Mutation score per run | Pooled |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 to 4 (`workflowz`, `orchestrate`) | 4 | 24/24 | 329 to 425 | 368 to 512 | 8 to 12 | 0.79 to 0.93 | 108/127, 0.85 |
| 9 or 10 (plan at width 3) | 2 | 24/24 | 436 to 488 | 622 to 836 | 20 to 25 | 0.74, 0.82 | 60/77, 0.78 |
| 12 (full plan, the 17/24 run excluded) | 5 | 24/24 | 373 to 439 | 807 to 923 | 20 to 28 | 0.79 to 0.97 | 142/157, 0.90 |

- **More agents do not change correctness.** Every run passes the hidden suite and the product code is the same
  size.
- **More agents write about twice the tests**, because the plan gives tests their own owners and three reviewers.
- **Test strength does not follow agent count reliably.** The per-run scores overlap across all three groups. The
  full 12-agent plan pools highest, but the plan cut to 9 or 10 agents pools lowest, and five runs per group cannot
  separate 0.85 from 0.90.

## Inkling 2: `tool_choice: "none"` keeps the tools and rules the call out (patch 140, 2026-11-28)

Upstream removes the tools from the prompt under `tool_choice: "none"`. Two costs for an agent's compaction
request: the prompt prefix no longer matches the cached conversation, and Inkling, reading a context full of tool
calls with no tools declared, still calls one, which the server returns as raw markup in `content`. Patch 140
keeps the tools and samples under a structural tag that requires a thinking or text kind after every
`<|message_model|>` header ([receipt](inkling2/tool-choice-none-handoff-ab.json)):

| oh-my-pi handoff probe, 8 samples | Upstream | Patch 140 |
|---|:---:|:---:|
| Structured handoffs at 94K tokens | 7 (1 raw-markup leak) | 7 (1 loop to the 32K limit) |
| Structured handoffs at 158K tokens | 6 (2 leaks) | 8 |
| Compaction after an agent turn at 158K: cached tokens, first token | 0, 77.2 s | 155,648, 2.3 s |

Banning only the invoke tokens is not enough: the call is decided at the header, where Inkling writes the tool
name, and a headed message without a content kind is dropped by the output parser (8 of 8 empty answers). A
request that only a tool can serve (a 142-token "check this file" prompt) loops under the grammar where upstream
leaked markup; agents send `none` to summarise, which the grammar serves.

## qwen38: a hybrid prefix-cache hit repeats the cold prefill bit for bit (patch 141, issue #37, 2026-11-28)

Issue #37 read a restored recurrent state as the source of hit-versus-cold divergence. It is not. A new probe
([`state_restore_probe.py`](../scripts/eval/state_restore_probe.py)) compares teacher-forced input logprobs after a hit with
a cold prefill of the same token ids, qwen38 no-spec, chunk 8192 ([receipts](qwen38-27b-fp8/exact-cache-hit-2026-11-28/)):

| Case, 25.6K prompt | Identical tokens | Mean / max change (nats) |
|---|:---:|:---:|
| Cold vs cold | 100 % | 0 / 0 |
| Hit restored at a cold chunk boundary (24576; 131072 at 132K) | 100 % | 0 / 0 |
| Cold with 4096-token chunks vs 8192 | 100 % | 0 / 0 |
| Cold with 7168-token chunks vs 8192 | 0.4 % | 0.020 / 1.19 |
| Hit restored off the chunk grid (23552, 24000, 24064) | 0.4–0.5 % | 0.018–0.021 / 0.46–0.97 |

Restoring a state is exact; the divergence is a cold-prefill property of how the forward is batched. A per-module
tensor dump of a hit against the cold chunk at the same positions found two causes:

- **rocBLAS picks its solution by row count.** The DeltaNet `in_proj_ba` (48 × 5120 bf16 per rank) is the one
  unquantised GEMM ahead of the recurrence. A 2048-row tail rounded one gate value of 1,024 rows one ULP away from the
  8192-row chunk; the recurrence and the attention layers carried it to every later token. The block-FP8 GEMM is
  row-count independent (`BLOCK_K` 128 at every M key, all its outputs identical in the dump).
- **Off-grid checkpoints were rounded to bf16.** A prompt end off the 64-token chunk grid stores the state at the last
  grid point, gathered from the chunk kernel's per-chunk copies `h` in bf16 while the cold run carries it in fp32; the
  next turn diverges exactly 64 tokens after the restore. The kernel already had an fp32 snapshot (`track_state`);
  the GDN entry did not pass it through.

Patch 141 serves `in_proj_ba` above 16 rows with one fixed Triton tile and threads the fp32 snapshot through, both on in
`qwen38`. After it, every prefill-path hit (off-grid restores, off-grid prompt ends, 25.6K and 132K, no-spec and DSpark)
keeps 100 % identical hidden states; at most two tokens per thousand show one logits-batching ULP (≤ 1e-4) and the
first generated token is identical. Cold prefill 7.3K / 58K / 197K: 2.672 / 22.44 / 97.07 s fixed, 2.675 / 22.43 /
97.09 s control, 2.668 / 22.45 / 97.14 s fixed again; needle 9/9 on both arms, capabilities 5/5 on both presets.
States produced by decode (one-row GEMVs, recurrent update) keep their own arithmetic and still differ from a cold
prefill by 0.02 nats, the same order as any change of chunk size.

nemotron-omni (Mamba2 + FP8 MoE, chunk 4096, `no_buffer`), same probe: a hit at a chunk boundary is exact; hits at
23552 and 24100 read 0.2–0.3 % identical, mean 0.073–0.089 nats, max 2.3–8.3; a cold prefill with 3072-token chunks
against the 4096 one reads 0.05–0.1 % identical, mean 0.086–0.100, max 8.2. Its hits carry no cache defect either:
the spread is the model's own sensitivity to how a prefill is batched, larger than qwen38's because a few tokens flip
their MoE routing. Making it bit-exact would need row-count-independent MoE and Mamba2 prefill kernels.

## qwen38: an agent's compaction keeps its cached prefix (patch 142, from the M4's patch 043, 2026-11-28)

oh-my-pi sends its handoff compaction under `tool_choice: "none"`. Patch 140 kept the tools there for Inkling only;
for `qwen3_coder` upstream still drops them, so the compaction prompt leaves the cached conversation. Patch 142 keeps
the tools and bans the parser's one-token call opener (`<tool_call>`) through `logit_bias`
([receipt](qwen38-27b-fp8/tool-choice-none-2026-11-28/)). qwen38 DSpark, a real oh-my-pi session, reasoning `xhigh`:

| Compaction after an agent turn | Control: cached, first token | Patch 142: cached, first token |
|---|:---:|:---:|
| 83K tokens | 0, 33.7 s | 82,880, 0.40 s |
| 139K tokens | 0, 62.5 s | 135,168, 2.44 s |

Handoffs 4/4 structured on both arms with no call markup: on qwen38 the patch earns its keep on prefix reuse. The
M4's second cause, a template that drops earlier thinking unless `preserve_thinking` is set, does not apply to the
`qwen38` template (it keeps thinking when the switch is unset); the `qwen36` templates keep it only when set.

## Inkling-2-Mini: DSpark speculative decoding on RDNA4 (patches 143–144, opt-in, 2026-11-28)

Upstream main's Inkling 2 DSpark path (draft, worker, kernels) backported onto v0.5.23 with the framework hooks it
needs, the Triton backend in place of FA4, and the verify run as decode rows (patch 144). Single request, 4 slots
([receipts](inkling2/dspark-2026-11-28/)):

| Input tokens | No-spec | DSpark, extend-kernel verify | Bundled draft, patch 144 | intuit draft, patch 144 |
|---|---:|---:|---:|---:|
| 27 | 80.5 | 95.7 | 111.3 | 124.6 |
| 8,789 | 76.3 | 56.0 | 98.9 | 121.8 |
| 70,126 | 67.8 | – | 87.5 | 77.7 |
| 236,611 | 51.9 | – | 46.0 | – |

- **The verify was the cycle.** An eager profile at 8.8K put 91.6 ms in the target verify against 6.2 ms in the
  draft, 25.6 ms of it the extend kernel walking the context for 8 rows: the split-KV verify routes decline a
  `score_mod` (Inkling's relative bias). Patch 144 runs the verify through the decode kernel, one row per draft
  token: verify attention 25.6 -> 2.4 ms.
- **Past ~150K it loses**: each of the 8 rows rereads the context (cycle ≈ 3.6 plain steps at 237K). The 3090's port
  reads it once per (token × head) tile and runs the draft's attention through the split-KV kernel in a
  bidirectional, block-anchored mode: 83.6 against 46.8 tok/s at 250K on their rig; that kernel is the next step.
- **Drafter:** intuit/Inkling-2-Mini-dspark (rev 826a1be, same architecture as the bundled `mtp.safetensors`)
  accepts 8.4 % more tokens per verify on the paired greedy probe (2.717 -> 2.946 over 24 prompts, 95 % 1.03–1.14);
  it is the preset default, as on the 3090.
- **Quality:** capabilities 4/4 as without DSpark; at T=1 the first-8-token distributions over 400 samples match the
  no-spec server (χ² ≤ 7.2 at ~5 degrees of freedom); natural needle 8/9, the miss a refusal that names the password
  it found (repeats 3/4; no-spec control 8/8, which 5 spec samples cannot separate). Greedy text differs from the
  no-spec server after the first words (8-row verify arithmetic), as on the qwen38 DSpark lane.
- Production stays no-spec at 32 slots (agent fan-out): DSpark graphs cover 4 requests and its gain is single-user.

Patch 145 ports the 3090's grouped relative-bias split-KV kernel for the verify's global layers and the draft's
bidirectional block pass. On gfx1201 the 16-row tile beats the 3090's 32 (an 8-row verify at a 245K prefix 4.83 ->
1.64 ms per global layer visit; windowed layers stay on decode rows, 0.16 vs 0.22 ms). intuit draft, single request:

| Input tokens | No-spec | Patch 144 | + grouped verify | + bidirectional draft (shipped) |
|---|---:|---:|---:|---:|
| 27 | 80.5 | 124.6 | 121.3 | 126.7 (1.57x) |
| 8,789 | 76.3 | 121.8 | 117.6 | 120.6 (1.58x) |
| 70,126 | 67.8 | 77.7 | 93.6 | 104.5 (1.54x) |
| 236,611 | 51.9 | 46.0 (bundled) | 56.4 | 70.5 (1.36x) |

Paired accept 0.983 of patch 144's (95 % 0.93–1.03); T=1 distributions over 400 samples at 4 concurrent requests match
no-spec; needle 8/9 again with a refusal ("I can't provide secret credentials"), and a matched refusal A/B on one cell
reads 16/16 found on both arms, so the scattered refusals (3 of 38 DSpark cells against 0 of 33) are not separable from
chance (Fisher p ≈ 0.24).

DSpark became the `inkling2` preset default, production included (the owner's choice for the gateway), knowing the
cost under load ([receipt](inkling2/dspark-2026-11-28/concurrency-dspark-vs-plain.json); production flags, 256 tokens
per request):

| Concurrent requests | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| Plain, total tok/s | 79.9 | 226.9 | 372.3 | 563.1 | 829.8 |
| DSpark, total tok/s | 123.0 | 225.5 | 275.3 | 341.0 | 468.0 |

The draft's KV pool takes the full pool from 437,562 to 359,770 tokens. Canonical sweep on the production preset:
125.2 / 120.8 / 104.9 / 70.5 tok/s at 27 / 8.8K / 70K / 237K. `INKLING_SPEC=0` restores the plain fan-out server.

Why DSpark loses under load ([receipt](inkling2/dspark-2026-11-28/concurrency-hip-kernels-x-dspark.json), total
tok/s): part is the known effect, a verify of 8 tokens per request makes the target batch 8x larger (vLLM ships
per-concurrency draft lengths with 0 at the top for it), and part is ours, the HIP decode kernels (136/139) serve at most
32 tokens per forward, so a verify leaves them from 5 requests up while plain decode keeps them to 32.

| Requests | Plain, HIP | DSpark, HIP | Plain, no HIP | DSpark, no HIP |
|---|---:|---:|---:|---:|
| 1 | 80.0 | 123.0 | 77.2 | 80.6 |
| 4 | 227.7 | 230.4 | 182.6 | 169.9 |
| 8 | 349.3 | 253.9 | 254.5 | 260.2 |
| 16 | 579.7 | 353.9 | 390.4 | 342.6 |
| 32 | 833.7 | 465.8 | 600.4 | 461.9 |

Without our kernels DSpark is 0.77x plain at 32 requests (the general effect); with them 0.56x. DSpark reads the same
from 8 requests up with or without them, which shows its verify runs none of them there.

Inkling prefill stays on the Triton extend kernel ([microbench](inkling2/prefill-attention-2026-11-29/microbench.txt)):
for a 4096-token chunk the 3090's grouped rel-bias kernel is 0.52x on global layers (274 vs 518 ms at a 245K prefix) and
0.85x on windowed ones. The 3090's prefill gain replaced a per-head kernel; ours wins only for few-row queries (patch 145).

Patch 146 (issue #44) gives DSpark a no-draft tier: from 5 concurrent requests the step verifies only the bonus token
and still feeds the draft context ([receipt](inkling2/dspark-adaptive-2026-11-29/concurrency-no-draft-tier.json)):

| Requests | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| Plain | 79.5 | 219.1 | 372.0 | 579.6 | 829.7 |
| DSpark | 123.0 | 230.4 | 253.9 | 353.9 | 465.8 |
| DSpark + no-draft tier | 122.6 | 226.6 | 336.8 | 521.9 | 760.6 |

The tier sits 8–10 % under plain from 8 requests; the width-1 forward costs what a plain step does, and the eager
draft-KV injection and conv-state commit add 1.1 ms per step at 32.
The tier is on by default in the `inkling2` preset, production included: 8 concurrent natural needles at 35K found 8/8
inside it, the sweep repeats within 1 %, and the single-request sweep is unchanged (125.4 / 70.4 tok/s at 27 / 237K).

Patch 147 runs the tier's global layers on decode rows instead of the grouped tile: 791.8 tok/s at 32 requests
(0.95 of plain), 540.4 at 16 and 345.5 at 8 (0.93); default T=1 sampling reads the same ratios. The switch point
stays at 5 requests ([receipt](inkling2/dspark-adaptive-2026-11-29/patch147-and-switch-point.json)): at 4, drafting
(211 tok/s sampled) and the tier (208) both trail plain (227) by 7 %, and from 5 the tier matches plain.

Patch 148 lets the bs 1–4 slot verify fewer drafts (draft 8, verify k). Single request, greedy: width 3 lifts a
low-acceptance essay from 75.9 to 88.3 tok/s (above plain decode's 80) but drops code from 190.1 to 136.3; the cycle
costs about 17.6 ms plus 0.85 ms per verify row. A cost-aware policy (argmax expected tokens per unit cost over
per-position acceptance EMAs) keeps the canonical prompts at full width and reads +5 % prose / +4 % code on a 12-prompt
T=1 mix, inside the run spread ([receipt](inkling2/dspark-adaptive-2026-11-29/narrow-widths-and-cost-policy.json)).
It stays opt-in; the default keeps full width below 5 requests. The distribution test's noise floor is a plain boot
against another plain boot: top-8 prefix chi2 9.8–11.5 on 7 dof at 1,200 samples.

## Inkling-2-Mini: LoopCD contrastive decoding costs 15 % and moves neither ARC nor HumanEval (patch 149, opt-in, 2026-11-29)

LoopCD-Logits (arXiv:2610.02185) decodes from `z_R + w (z_R - z_1)`: the final loop pass pushed away from the first,
`w = 0.5 (1 - (p1 - p2))`. Patch 149 ports the M4's patch 053 to SGLang (`INKLING_LOOPCD=1`): six reference visits
per token (the coda on the first-pass state, with caches of their own), rows inside thinking blocks unguided,
control tokens kept at the final pass's probabilities. Receipts: [gates](inkling2/loopcd-2026-11-29/gates.json),
[cost and quality](inkling2/loopcd-2026-11-29/cost-quality-summary.json).

| Gate | DSpark preset | Plain preset |
|---|---|---|
| Strength 0 against LoopCD off: warm prefill rows / one-at-a-time streams | 1799 of 1799 / 12 of 12 identical | same |
| Reference visits against a one-pass model sharing the weights | not bootable (the draft reads skipped visits) | 1799 of 1799 / 12 of 12 identical |
| Thinking rows, on against off (warm and cold prefill) | 549 of 549 identical | 549 of 549 identical |
| Text rows against `(1 + w) z_R - w z_1`, 19,619 token pairs | max residual 1e-05 | 1e-05 |
| Decode rows: guide fraction over 343-369 rows per run (stock server control) | 1.01, 1.02 (0.00, 0.02) | 1.01, 1.00 (0.00, -0.01) |
| Best token changed by the guide: guided server wrote the guided one | 239 of 270 | 231 of 263 |

| Cost | Stock | LoopCD |
|---|---|---|
| DSpark decode at 27 / 8.8K / 70K / 237K input (tok/s, two boots each) | 122.5 / 117.6 / 102.7 / 64.3-68.2 | 103.5-105.2 / 100.7 / 88.3 / 60.1 |
| Plain decode, same contexts | 76.2 / 73.6 / 65.4 / 50.5 | 63.9 / 60.9 / 54.8 / 42.8 |
| Cold prefill of 8.8K / 70K tokens (s) | 2.96 / 27.8 | 3.28 / 30.8 |
| 32 requests, DSpark preset (tok/s total, two boots) | 645, 780 | 651, 651 |
| KV pool at 32 slots, DSpark (tokens) | 359,770 | 323,640 |
| DSpark accept length | 2.895 | 2.896 |
| Capabilities / needle to 144K | 4 of 5 (no video input) / 9 of 9 | same |

Quality, greedy at 32 concurrent, default thinking effort (`scripts/eval/loopcd_quality_probe.py`, HumanEval
programs run in a bwrap sandbox): ARC-Challenge 1,172 questions reads stock 96.76 / 96.25 / 96.67 % against LoopCD
97.01 / 96.76 / 96.16 % over three paired boots, HumanEval 156 / 151 / 151 against 149 / 150 / 152 of 164. No pair
is significant (McNemar p 0.07 to 1.0), and two stock boots differ as much as stock differs from LoopCD (ARC 6
questions, HumanEval 5 programs). Batched greedy streams are not reproducible across boots, so a pair of boots is
the unit. The oMLX gains (ARC +2.3 points, HumanEval +3) did not reproduce here; the M4's SWE-bench question stays
open and is the user's call (a 300-instance lane).

Limits. Prompt-token logprobs (`input_token_logprobs`) come from the final pass and are not guided. Inkling ignores
`reasoning_effort: "none"` on the chat endpoint (it still opens a thinking block), so a no-thinking section measures
nothing. The M4's lazy mode (skip reference visits inside thinking blocks, replay on close) is not ported (#47); it would
recover most of the decode cost on agentic traffic, which is mostly thinking. One cold prefill in about 1,100
deviates slightly from its repeats on the stock tree (#48, [repeat](inkling2/loopcd-2026-11-29/cold-prefill-repro-stock.json),
total variation 0.027, best token unchanged); the gates read warm rows and one-at-a-time streams for that reason.

## Inkling-2-Mini: lazy LoopCD recovers most of the decode cost on thinking rows (patch 150, opt-in, issue #47, 2026-11-29)

A thinking row is not guided, so its reference visits only keep the reference caches current. With
`INKLING_LOOPCD_LAZY=1` a decode or verify step whose rows are all thinking skips them (a second graph set, 1 to 4
requests), keeps the first-pass states in a ring, and an extend over the put-off positions catches the caches up
before the next guided row. One request, 80-token thinking continuations, tok/s (DSpark: both arm orders, first /
second; plain: one order; [speed-ab.json](inkling2/loopcd-2026-11-29/lazy/speed-ab.json)):

| Input tokens | DSpark stock | DSpark LoopCD | DSpark lazy | Plain stock | Plain LoopCD | Plain lazy |
|---|---|---|---|---|---|---|
| 27 | 122.1 / 120.9 | 105.1 / 104.9 | 117.3 / 117.3 | 77.0 | 63.9 | 75.0 |
| 8,789 | 117.5 / 118.0 | 100.7 / 100.6 | 112.7 / 112.7 | 73.4 | 61.2 | 71.3 |
| 70,126 | 101.3 / 102.6 | 79.2 / 87.5 | 95.0 / 95.3 | 65.6 | 54.9 | 62.4 |
| 236,611 | 69.1 / 69.6 | 58.8 / 60.5 | 67.6 / 67.8 | 49.1 | 42.9 | 49.5 |

Thinking rows go from 0.83-0.87x of stock to 0.93-1.01x. Under concurrent thinking load, total tok/s at 2 / 3 / 4
requests: DSpark lazy 145-151 / 161-166 / 204-220 against 137 / 155 / 189-199 non-lazy (stock 160 / 180 / 227);
plain lazy 126 / 155 / 207 against 109 / 134 / 184 non-lazy (both orders agree within 1 tok/s) and 133 / 161 / 221
stock (the first stock boot read 111 / 135 / 177 on the same code, a slow outlier). At eight requests the skip set does not apply and the arms
agree (DSpark 268 and 281 against 283; plain 301 against 301, stock 361). Cold prefill is unchanged from non-lazy LoopCD
(30.8-31.2 s against 30.6-30.8 s at 70K; stock 27.6-28.1 s). The catch-up is exact to the decode-versus-prefill floor
([receipts](inkling2/loopcd-2026-11-29/lazy/)): on streams that think and then answer, guided rows sit 0.0027
(plain) and 0.0042 (DSpark) in mean total variation from the server's own guided prefill rows, against 0.0026 and
0.0042 without lazy mode, with guide fractions of 0.94 to 1.07 either way; a server that serves the first-pass
logits reads 0.019 against 0.022 over 1,900 rows. The sampled needle to 144K reads 8 or 9 of 9 on every arm, stock
included; capabilities unchanged. Answer rows keep
the full cost, and so does any batch with a guided row in it.

## A prefill with NaN logits is aborted and not cached (patch 151, issue #48, 2026-11-29)

One stock cold prefill in a few thousand returned all-NaN logits on Inkling-2-Mini; upstream sanitizes the row,
samples from it and inserts the state into the prefix cache, which then served NaN to 440 later rows on that
prefix. Patch 151 flags a prefill row holding NaN before the sampler runs; the scheduler finishes that request with
a 500 ("Prefill returned non-finite logits; retry the request"), logs it, and skips the cache insert. Gate with one
injected NaN prefill per boot ([receipts](inkling2/prefill-nan-guard-2026-11-29/)): on DSpark and plain the poisoned
request fails and its repeat runs cold (0 of 870 tokens cached) and succeeds while the nine other repeats hit the
cache; with the guard off the poisoned prefill is answered and cached (832 of 870). The injection poisons the
logits, not the KV state, so the gate covers detection and cache handling, not the fault itself; its cause and the
1-in-1,100 small drift are the subject of patch 152 (next section). Decode rows are not checked, and a request that hits an already poisoned
prefix fails instead of repairing it.

## Non-reproducible Inkling prefills are a transient BF16 GEMM fault; the projection is now verified (patch 152, issue #48, 2026-11-30)

Per-stage hashes of 13,700 repeated cold prefills put every first deviation in the key or value projection of a
global layer (20 keys, 5 values, no query rows, either card): the BF16 `F.linear` (rocBLAS) over more than 32 rows
returns different bits for the same input on a back-to-back second call, once in 10,000 to 55,000 calls. Local
layers and decode (our HIP kernels) never deviated, and a standalone single-card loop did not reproduce it. Patch 152
computes both projections twice, compares, and recomputes until two results agree
([receipts](inkling2/prefill-projection-verify-2026-11-30/)). Trace boot: 38 mismatches detected and repaired (17
keys, 21 values, both cards, none without agreement) and 0 deviating prefills of 4,560, against 4 to 11 before.
Cold prefill at 8.8K / 70K / 237K, boots in the order off, on, off, on: 3.02 / 28.2 / 135.7, 3.06 / 28.2 / 137.0,
3.01 / 27.4 / 134.7, 3.06 / 28.6 / 137.0 s, about +1 %; capabilities 4/5 as before. Output is bit-identical to the
single call. An FP32 GEMM for the same product was fault-free in 1.3 million pairs but measured 14.8 against 1.1 ms
per call and +8 to +14 % cold prefill, and is not bit-equal: dropped. The query projection and the other BF16 GEMMs
of the prefill are not verified (none seen failing); the rocBLAS cause is not found. The NaN guard (patch 151) stays.

## Inkling-2-Mini DSpark: int32 slot tables help the kernel, a cast at the call site does not (issue #49, 2026-11-30)

The 3090 rig found int64 slot tables cost its rel-bias extend kernel 30 to 40 %. Our port (patch 145) gets int64
tables too. Kernel alone, 8-token verify on a global layer: 1.90 to 1.68 ms at 245K, 0.64 to 0.57 ms at 70K, flat at
8K and on windowed layers, output bit-identical ([receipts](inkling2/int32-slot-tables-2026-11-30/)). Serving was
negative twice. A cast kept on the forward metadata survives into graph capture and the graph reads stale slots
(80 tokens took 75 verify steps instead of 26, capabilities 1 of 5). A cast at every call is correct but copies the
whole graph-mode table (`max_num_tokens x max_context_len`): the cycle went 24.9 to 38.7 ms at 27 tokens and 42.3 to
52.3 ms at 237K. Reverted. The ceiling of a correct version (int32 table at the source) is about 4 % of a cycle at
237K and 2 % at 70K.

**Patch 174 (2026-12-19): the int32 table at the source.** A persistent int32 rail is packed next to the int64 one
before each graph replay; only the rel-bias kernel reads it. Four boots per run in both orders
([receipts](inkling2/int32-slot-rail-2026-12-19/)): DSpark cycle 39.25 / 39.32 -> 38.37 / 38.35 ms at 210,324
tokens and 40.50 / 40.57 -> 39.56 / 39.53 ms at 230,038 (decode 75.5 -> 77.2 and 73.7 -> 75.6 tok/s), 28.98 / 28.96
-> 28.68 / 28.63 ms at 70,126, flat at 27 and 8.8K tokens, accept length unchanged. Greedy replies at 35K, 144K and
220K, and four concurrent cells of 2K to 76K tokens, byte-identical on every boot. Adopted, default on
(`SGLANG_RDNA4_INKLING_I32_SLOTS=0` turns it off). About 2.4 % of the cycle at depth against the 4 % ceiling.
At the production flags (32 slots, LoopCD, decode graphs to 32, pool ratio 0.25, memory fraction 0.82; six boots,
[receipts](inkling2/int32-slot-rail-2026-12-19/prod-flags/)) the pool (303,074 tokens), capabilities (4/5; Inkling
rejects video parts) and decode at 1 / 8 / 32 requests (86.0-86.9 / 287-291 / 665-671 tok/s, two runs per boot in the
control) match the int64 rail. Four concurrent greedy cells (2K to 76K tokens): every int32 run on three boots and
both runs of one int64 boot give the same four replies; the other int64 boot of each job (the first int64 boot after
an int32 one) differed from char 0 to 385, and also between its own two runs. The check's single-run outliers (225.7
tok/s at 8 requests on int32, 69.3 at one request on int64) did not repeat.

## Per-channel FP8 linear on gfx1201: the served fallback costs 1.4 to 1.9 times its own GEMM (issues #18, #64, 2026-12-20)

The local FP8 builds (per-channel weights, dynamic per-token activations: gemma4-31b, qwen36-27b, qwen3vl-32b and the
Gemma 4 26B / Qwen3.6 MoE FP8 directories) serve every dense linear through `apply_fp8_linear`, which on gfx12 ends
in `_apply_fallback_scaled_mm`: the activation quantized by about eight ATen launches, `torch._scaled_mm` with unit
scales into an fp32 M x N buffer, two fp32 multiplies and a cast. Job 6650z timed it at the served per-rank shapes
against its GEMM alone, `triton_scaled_mm` (scales in the epilogue) and hipBLASLt rowwise scales
(`scripts/bench/bench_fp8_channelwise_linear.py`; weight copies past the MALL cache, HIP-graph replay at M 1;
[receipts](profiling/fp8-channelwise-linear-2026-12-20/)). Summed over the layers, per decode token (M 1, graph) and
per prefill chunk of 1,024 tokens:

| linear time | served | GEMM alone | triton_scaled_mm | rowwise |
|---|---:|---:|---:|---:|
| Gemma 4 31B, one decode token (47.4 ms at 21.1 tok/s) | 35.9 ms | 25.8 | 29.0 | 40.3 |
| Gemma 4 31B, one 1,024-token chunk | 265 ms | 149 | 188 | 200 |
| Qwen3.6-27B, one decode token (57.5 ms at 17.4 tok/s) | 27.0 ms | 18.9 | 22.9 | 29.9 |
| Qwen3.6-27B, one 1,024-token chunk | 195 ms | 103 | 135 | 139 |

Per call the fallback adds 34 to 46 us of launches over its GEMM at decode and two fp32 passes over M x N at
prefill. `triton_scaled_mm` beats it on every Gemma shape but not on Qwen's gate_up below M 64 (219 against 203 us
at M 1); rowwise loses at decode. The triton and rowwise arms also ran M 4096 (the served and GEMM arms stop at
2048) with no fault and no GPU reset. Against the dequantized product the GEMM, triton and rowwise arms differ by
bf16 rounding (rel-L2 0.0016); the served arm reads 0.018 because it quantizes the activation in bf16 with its own
scale while the reference used `per_token_group_quant_fp8`'s codes. The fallback's own arithmetic in two Triton
launches around the same GEMM is the candidate.

Job 6650zz ran that candidate (one Triton quantizer that reproduces the bf16 scale and code rounding, the same
`torch._scaled_mm`, one Triton epilogue for both scales, the bias and the cast; a dev tree, switch
`SGLANG_HIP_FP8_FALLBACK_FUSED`). In the bench its output is bitwise equal to the served arm on 132 of 132 shape x M
cells and its quantizer's codes and scales equal `scaled_fp8_quant`'s on 42 of 42 inputs (normal and heavy-tailed,
M 1 / 7 / 64). `scripts/bench/test_fp8_fallback_fused.py` then toggled the switch inside the patched modules: 138 of
138 rows bitwise equal (normal, heavy-tailed, with bias, per-tensor weight scale, M 1 to 2048, eager and HIP-graph
replay). Summed over each model's shapes the patched call is 1.32 / 1.33 times faster at M 1 (Gemma 4 31B /
Qwen3.6-27B; 1.26 / 1.34 under graph replay), 1.52 / 1.49 at M 32 and 1.53 / 1.64 at M 1024. No GPU reset.

Serving, job 6658 ([receipts](profiling/fp8-channelwise-linear-2026-12-20/serving-6658/)), presets as shipped from
the dev tree, boots off / on / on / off per model. The greedy replies at 8K and 33K are identical on all four boots
of each model, capabilities 5/5, no faults. Adopted as patch 176 (default on on HIP).

| | Gemma 4 31B off | Gemma 4 31B on | Qwen3.6-27B off | Qwen3.6-27B on |
|---|---:|---:|---:|---:|
| decode at 22-26 tokens | 21.19 / 21.15 tok/s | 24.86 / 24.83 | 17.40 / 17.38 | 19.46 / 19.48 |
| decode at 29K | 20.21 / 20.18 | 23.54 / 23.51 | 17.05 / 17.05 | 19.03 / 19.02 |
| cold prefill, 58K tokens | 63.80 / 64.21 s | 59.29 / 59.35 | 38.25 / 38.20 | 34.22 / 34.18 |
| turn of 8,192 tokens behind 63K | 7.29 / 7.37 s | 6.98 / 7.00 | 4.05 / 4.04 | 3.69 / 3.69 |

## Gemma 4 31B serves the local FP8 build: image and video work (issue #12, 2026-12-19)

The in-house AWQ build carried no `vision_tower.*` weights and is no longer on disk. The FP8 build next to it came
from `scripts/quantize/quantize_fp8_manual.py` on the upstream BF16 (its config's ignore list and compressed-tensors
version 0.14.0.1 match the caster's first revision): per-channel FP8 weights, per-token FP8 activations, vision tower
and lm_head in BF16. Job 6646 ([receipts](gemma4-31b/fp8-repoint-issue12/)), preset flags with the FP8 model:
capabilities 5/5 on both boots that ran them, image "a red circle with a black outline on a white background",
video "a red circle moves from the left side of the frame to the right"; KV pool 348,563 tokens at the preset's
131,072 context. At chunk 1024: cold prefill 90.5 s at 58,749 tokens and 335.5 s at 124,815; a turn of 2,048 / 8,192
tokens behind 118K 5.4 / 20.0 s; decode 21.1 tok/s at 26 tokens (52.6 ms a token at 118K), against 37.0 for the AWQ
build. Greedy replies at 34K and 102K identical across two boots. Chunk 8192 runs out of memory at the first long
request (two boots; GPU 0 had 44 MiB free at memory fraction 0.92). The preset now defaults to the FP8 build;
`MODEL=` still serves an AWQ build.

README row (job 6649x, canonical settings): 21.1 / 20.4 / 20.1 / 19.1 tok/s at 26 / 7.4K / 29K / 110K tokens.
Middle chunk sizes (job 6649z, boots 1024 / 2048 / 4096 / 4096 / 2048 / 1024,
[receipts](gemma4-31b/chunk-mid-6649z/)): 2048 against 1024 cold prefill 89.1 / 88.6 against 90.4 / 90.3 s at 58,749
tokens and 327.5 / 326.6 against 335.2 / 335.1 s at 124,815, an 8,192-token turn behind 122K 19.4 against 20.0 s,
decode unchanged; the 32K greedy reply changes wording (same answer) and is stable per chunk size. Chunk 4096 hung
card 2 four seconds into the first 32K prefill on both of its boots: "HW Exception ... GPU Hang", both ranks' Python
stacks in `_apply_fallback_scaled_mm` (the per-channel FP8 linear: `torch._scaled_mm` with unit scales into an fp32
M x N buffer, then the scales in fp32), then MES `REMOVE_QUEUE` timeouts and a mode-1 reset that recovered the card
([excerpt](gemma4-31b/chunk-mid-6649z/c4096-hang-excerpt.log)). The 1024 / 2048 boots after it ran clean. Not
adopted: 2048 is worth 2-3 % and sits one step below a size that hangs. The per-channel FP8 linear path is measured in
the section above (job 6650z).

Extend tile 16,16,4 at head dim 512 (job 6650, patch 175 entry): cold prefill 335.9 -> 217.1 s at 124,815 tokens and
an 8,192-token turn behind 117K 20.0 -> 12.4 s, needles and the two-needle probe unchanged; adopted in the preset.

## Gemma 4 26B-A4B local FP8 build serves 262K context: 56.6 tok/s short, 50.0 at 198K (2026-12-20)

Job 6660 ([receipts](gemma4-26b-fp8-bringup-2026-12-20/)): the `gemma4` preset pointed at the local FP8 build with
`--chunked-prefill 1024`, three boots (16K, 131K, 262K context). Every boot: capabilities 5/5, no fault, traceback or
OOM, about 29.3 GiB per card.

| Context | Needles | Decode (actual input tokens) | Cold prefill |
|---:|---|---|---|
| 16K | 3/3 at 12K | 56.1 tok/s (26), 54.7 (11K) | 12K in 2.6 s |
| 131K | 9/9 to 127K | 56.4 (26), 54.7 (29K), 52.2 (110K) | 98K in 55.9 s, 127K in 87.8 s |
| 262K | 9/9 to 229K | 56.6 (26), 54.8 (29K), 50.0 (198K) | 131K in 92.8 s, 229K in 260 s |

The 117K decode row on the 262K boot read 41.1 tok/s with a 24 to 51 range over three runs, against 52.2 at 110K on
the 131K boot: one slow run, to be re-measured before it is quoted. The AWQ build the preset serves by default is
faster at short input (77 tok/s; its deepest README row is 71 at 14K) and has no same-method deep rows, so the two
builds are not yet ranked at depth.

**Preset repointed, with patch 176 (job 6665, [receipts](gemma4-26b-fp8/)).** The boots above ran before the fused
per-channel FP8 fallback (patch 176) reached the serving tree. With it, the `gemma4` preset as shipped (FP8 build,
262,144 context, chunk 1024), canonical sweep, 5 runs: 78.5 tok/s at 26 input tokens, 75.5 at 7.4K, 74.7 at 29K,
70.1 at 117K, 66.6 at 198K; capabilities 5/5, no fault. The 117K row repeated after the 198K row reads 69.9
(69.8 to 69.9), so the slow run above did not recur. Short decode is 39 % above the pre-patch boot (two boots, not a
same-boot A/B). The AWQ checkpoint the preset used to name is no longer the default; `MODEL=` still serves it.

## Gemma 4 31B: CUDA graphs are worth 17 to 34 %; the assistant draft is not worth serving yet (issue #50, 2026-11-30)

The `gemma4-31b` preset ran eager on the rule that graphs do not help compute-bound dense decode. Measured, they do:
canonical sweep at 25 / 7.4K / 29K / 110K tokens, eager 27.7 / 27.1 / 27.1 / 26.5 tok/s against 37.0 / 35.2 / 34.2 /
31.1 with graphs ([receipts](gemma4-31b/assistant-draft-2026-11-30/)); needle 9/9 to 103K, a 2,562-token generation
clean, capabilities unchanged. Graphs are now the preset default. The FP8 build of the same model gains too (15.2 to
about 19.5 tok/s plain) and passes 5/5 capabilities including vision and video, where the AWQ checkpoint is text only.
Upstream's frozen-KV assistant draft (`--speculative-algorithm NEXTN` with `gemma-4-31B-it-assistant`, draft
unquantized) boots unpatched and accepts 2.5 to 3.9 of 4 drafted tokens, but one cycle costs 3.4 plain steps on FP8
and 6.5 on AWQ: FP8 with graphs 21.3 to 22.1 tok/s against 17.4 to 19.9 plain, AWQ 10.4 to 13.8 against 27 eager
plain. Not adopted. The AWQ loss is the 4-row verify (no fast AWQ path above one row); the FP8 cycle is draft-step
bound. Rows use EOS-terminated 51 to 256 token continuations, so draft rows are continuation-bound.

## Inkling-2-Mini: LoopCD-Hidden costs nothing per cycle; fixed strength, plausibility cutoff and per-request strength added (patch 153, issue #54, 2026-11-30)

A read of the two LoopCD papers (arXiv:2610.02185, arXiv:2609.24196) and five other ports listed four options patch
149 lacked. Patch 153 adds them, all off by default. Receipts:
[gates](inkling2/loopcd-variants-2026-11-30/gates.json),
[cost and quality](inkling2/loopcd-variants-2026-11-30/cost-quality-summary.json).

| Option | Switch | Gate (DSpark preset, 1,799 warm and 114 cold prefill rows) |
|---|---|---|
| LoopCD-Hidden | `SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden` | strength 0 equals stock on every row; at 0.25 the coda input of a 109-row request is `h_R + 0.25 (h_R - h_1)` bit for bit on 80 rows and `h_R` on the 29 thinking rows, and all 43 dumps ahead of the contrast equal stock |
| Fixed strength | `SGLANG_RDNA4_INKLING_LOOPCD_ADAPTIVE=0` | formula residual 0.0, control tokens unchanged |
| Plausibility cutoff | `SGLANG_RDNA4_INKLING_LOOPCD_ALPHA=0.1` | formula residual 0.0 on the kept tokens, no token under the cutoff listed, 1,213 of 1,286 text rows had tokens masked |
| Per-request strength | `"custom_params": {"loopcd_strength": x}` | a request asking 0 equals stock on every row; asking 0.25 matches the 0.25 formula (residual 1e-05) |

The default logit mode is unchanged (formula residual 1e-05, as under patch 149), and two stock boots are identical.

Cost, one request, boots in the order off, hidden, logits and back (median of both rounds; a DSpark cycle is one
draft plus verify step, the unit that does not depend on the continuation):

| | Stock | Hidden 0.25 | Logits 0.5 |
|---|---|---|---|
| ms per cycle at 27 / 8.8K / 70K / 237K input | 25.0 / 26.0 / 30.7 / 42.2 | 25.0 / 26.0 / 29.7 / 42.8 | 28.9 / 30.2 / 34.5 / 48.6 |
| Cold prefill 8.8K / 70K, s | 2.97 / 27.8 | 2.98 / 27.9 | 3.31 / 31.0 |
| 32 concurrent, tok/s (round 1, round 2) | 687, 779 | 727, 777 | 649, 644 |
| KV pool, tokens | 359,770 | 359,770 | 323,640 |
| Accept length, answer / thinking rows | 2.73 / 2.90 | 2.64 / 2.92 | 2.72 / 2.90 |

Hidden mode keeps the stock cycle, prefill, concurrency and pool: the contrast is two FP32 `addcmul` over the row
states. Both modes lower tok/s on answer rows through acceptance, not cycle time: the fixed 256-token answer at 8.8K
took 58 cycles on stock, 84 hidden, 110 logits (167 / 111 / 77 tok/s), since the draft predicts the stock
distribution. Quality, greedy, 32 at a time, one boot each: ARC-Challenge 1,130 / 1,136 / 1,134 of 1,172 (stock /
hidden / logits), HumanEval 150 / 152 / 151 of 164 with default thinking and 157 / 160 / 156 without; no pair is
significant (McNemar p 0.24 to 1.0). Capabilities 4/5 on all three. Natural needle at default sampling: 9/9 stock
and logits, 8/9 hidden, the miss being a sampled refusal ("I can't reveal passwords or secrets") at 8K. Four
repeats of the six cells to 59K read 24/24 hidden and 23/24 stock
([receipts](inkling2/loopcd-variants-2026-11-30/needle-repeat/)), so the miss is sampling noise.

Limits: hidden mode contrasts every row of every forward, prompt rows included, so its KV state differs from
stock's and a server must not switch modes over a live cache; it does not combine with lazy mode or the per-request
strength. The per-request strength holds for a request slot from its prefill.

## Inkling-2-Mini: no LoopCD setting raises the SWE-bench resolve rate; guided thinking shortens sessions by a third (issues #52, #54, 2026-12-01)

Eight paired batches of 12 SWE-bench Lite instances (96; each batch 7 resolved and 5 unresolved in the omp v5
lane), every arm on the same instances with stock re-run inside the batch, arm order rotated. Production flags
(DSpark, 32 slots), omp scaffold, three shards, Docker sandbox with neutral cues, 1,800 s timeout. Receipts:
[batches](inkling2/loopcd-swebench-tuning-2026-11-30/batches.json),
[paired](inkling2/loopcd-swebench-tuning-2026-11-30/paired-vs-stock.json).

| Arm | Instances | Resolved | Stock, same instances | Gained / lost | Sessions faster than stock | Session time vs stock |
|---|---|---|---|---|---|---|
| Stock (LoopCD off) | 96 | 60 | 60 | | | 47,169 s |
| Hidden 0.25 | 96 | 57 | 60 | 3 / 6 | 57 of 96 (p 0.08) | 0.86x |
| Hidden 0.25, guided thinking | 96 | 60 | 60 | 4 / 4 | 52 of 96 (p 0.48) | 0.96x |
| Logits 0.5, guided thinking | 96 | 57 | 60 | 4 / 7 | 76 of 96 (p < 0.001) | 0.66x |
| Logits 0.5 (patch 149 default) | 48 | 28 | 32 | 1 / 5 | 11 of 40 (p 0.006, slower) | 1.70x on 40 |
| Logits 0.25 / 1.0 | 24 | 14 / 14 | 16 | 0 / 2 each | 9 / 12 of 24 | 1.13x / 1.07x |
| Logits fixed 0.25 / cutoff 0.1 | 24 | 15 / 15 | 16 | 0 / 1 each | 12 / 9 of 24 | 0.96x / 1.00x |

No arm differs from stock on resolved instances (exact McNemar p 0.22 to 1.0); none is ahead. The session-time
effects are real in two arms: logit mode with thinking rows guided ends sessions sooner on 76 of 96 instances
(median 216 s against 330 s), and the patch 149 default, which leaves thinking rows unguided, is the slowest
arm and the only one behind stock by more than three instances. Caveats: the logits 0.5 arm's batch 3 resumed
from a partial run, so 8 of its 48 session times are missing; the four older arms of batch 2 ran before the
12 GiB container cap.

Where the time goes, from the omp session transcripts of all 528 sessions
([receipt](inkling2/loopcd-swebench-tuning-2026-11-30/session-tokens.json); means per instance, stock on the same
instances in brackets):

| Arm | Turns | Thinking tokens | Answer and tool-call tokens | Thinking per turn | Answer per turn |
|---|---|---|---|---|---|
| Stock | 52.4 | 17,053 | 4,435 | 325 | 85 |
| Hidden 0.25 | 48.9 | 14,948 | 3,933 | 306 | 80 |
| Hidden 0.25, guided thinking | 49.9 | 15,635 | 4,138 | 314 | 83 |
| Logits 0.5, guided thinking | 34.3 | 7,796 | 2,861 | 227 | 83 |
| Logits 0.5 (48 instances) | 39.9 (53.2) | 11,766 (17,047) | 3,415 (4,244) | 295 | 86 |

Guiding thinking rows in logit mode cuts thinking by 30 % per turn and the turn count by 35 %; answer tokens per
turn do not move. Thinking is lower than stock on 84 of 96 instances and turns on 87 of 96 (sign test p < 0.001).
Logit mode without guided thinking also takes fewer turns (33 of 46, p 0.005) but generates slower, 629 s
against 406 s of generation per instance, so its sessions are longer. Hidden mode changes neither number
beyond noise. Shorter sessions therefore mean a shorter investigation, not faster tokens.

Disposition: LoopCD stays opt-in and is not a quality lever on this benchmark. If it is enabled for speed of
agentic sessions, the setting is `SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING=1` at strength 0.5, at 3 fewer
resolved of 96 (not significant).

Rescored after the scorer repair of issue #74 (2026-12-16): stock 66, hidden 64, hidden with guided thinking 65,
logits with guided thinking 62 of 96 (4 fewer than stock, p 0.42); no arm differs from stock (p 0.22 to 1.0). The
table above keeps the counts as scored at the time.

## Paged experts on ROCm: a 37 GB MoE on one 32 GB card (patch 155, 2026-12-03)

Upstream paged experts (`--enable-paged-experts`, LMSYS blog 2026-12-02) keeps K routed experts per layer on the
GPU and pages the rest from pinned host RAM with a graph-captured decide and copy kernel. As shipped in v0.5.23 the
JIT kernel did not build on ROCm (`cuda_runtime.h`, a 32-bit shuffle mask, CUDA-only tensor matchers); patch 155
fixes that and adds an `active` log line. Upstream kernel and unit tests pass 28/28 on gfx1201.

| Qwen3.6-35B-A3B-FP8, greedy, 4 prompts | GPU weights | Decode tok/s |
|---|---:|---:|
| TP=2, unpaged (reference) | 2 x 18.48 GB | 34 to 36 |
| 1 card, K=128 of 256 | 19.98 GB | 27 to 29 |
| 1 card, K=64 of 256 | 12.45 GB | 21 to 24 |

K=64 and K=128 produce byte-identical text on all four prompts, so residency does not change the result; the TP=2
reference diverges after 15 to 70 tokens by reduction order (an unpaged one-card reference does not fit). Disposition:
keep as an opt-in Candidate. Inkling-2-Mini is not covered: `Inkling2MoE` calls its own HIP expert kernel and never
builds a `FusedMoE`, so the flag is accepted and does nothing. The v0.5.23 code has no NVMe tier
(`--paged-experts-enable-disk`, upstream PR 49195) and no pre-copy; DeepSeek-V4-Flash needs both plus a gfx1201 FP4
expert runner (issue #56). Receipts: [`paged-experts/rocm-bringup-2026-12-03/`](paged-experts/rocm-bringup-2026-12-03/).

## Qwen3.8-27B looped: half the thinking at the same SWE-bench resolve rate (patch 154, opt-in, issue #55, 2026-12-03)

A port of the loopedqwen v3.1 adapter (github.com/jasontitus/loopedqwen, MIT; 62.85M parameters trained on
frozen Qwen3.8-27B: SFT with T sampled 2..4 and a KL anchor to the stock model, then unit-test RLVR) to the
qwen38 preset: layers 24..39 run T times, each extra pass with a gated workspace entry, cross-pass mixers and
rank-16 LoRA, plus LoRA on layers 40..51. `QWEN38_LOOP=2`; no draft. Receipts:
[loopedqwen-2026-12-02](qwen38/loopedqwen-2026-12-02/).

| Arm (SWE-bench Lite, omp, 36 paired instances) | Resolved | Gained / lost | Turns | Thinking tokens | Thinking per turn | Session time |
|---|---|---|---|---|---|---|
| Stock (no draft) | 23 | | 49.0 | 29,062 | 593 | 1,584 s |
| T=2 | 21 | 2 / 4 | 32.2 | 14,311 | 445 | 1,164 s |
| T=3 + LoopCD-Hidden 0.15 | 21 | 1 / 3 | 34.1 | 16,299 | 478 | 1,792 s |

No resolve difference is significant (p 0.63 to 0.69). T=2 thinks less on 31 of 36 sessions and takes fewer
turns on 28 (p < 0.002); answer tokens per turn do not move (146 against 160). HumanEval 161 / 162 / 161 against
159 and ARC 158 / 159 / 160 against 161 of 164 (T=2 / T=3 / T=3 + CD; McNemar p 0.25 to 1.0); HumanEval tokens
fall 42 to 46 %, all of it in stock's runaway answers (4 cap hits against 0 to 1), while easy ARC questions
think twice as long. Decode runs at about 0.6x stock at T=2 because the extra pass is unfused (LoRA as separate
GEMMs, fused input paths off on LoRA layers), so T=3 sessions end up longer than stock. The same mechanism as
Inkling's guided LoopCD: a shorter investigation, not faster tokens.

Disposition: opt-in at T=2. Open: fuse the extra pass, LoopCD-Hidden on thinking rows only, a draft for the
looped model, a larger sample.


## Qwen4-35B-A3B on SWE-bench Lite: sessions reach the wall on thinking length, not shard load, and oh-my-pi names no reasoning effort (2026-12-08)

The `qwen4-omp-v5` cell (153 of 300) ended 119 sessions at the 30 minute wall (rollout elapsed at or over 1,700 s).
Three measurements on the cause. Receipts:
[`qwen4-35b-a3b-fp8/swe-wall-2026-12-08/`](qwen4-35b-a3b-fp8/swe-wall-2026-12-08/).

| Measurement | Result |
|---|---|
| Lane, per session (300 at 6 shards) | 36.5 turns; 35,927 output tokens, 30,711 of them reasoning (85 %); 842 reasoning and 143 answer tokens per turn; 34.7 tok/s per stream (median) |
| Lane, per turn (10,938) | mean 985 output tokens, median 380, p90 2,532, p99 7,563; the 1,476 turns over 2,048 tokens (13 %) hold 57 % of all output |
| 27 wall sessions rerun at 2 shards | 50.7 tok/s per stream; 17 hit the wall again; 70,884 output tokens against 53,704 and 1,515 reasoning tokens per turn; resolved 6 against 6 (5 gained, 5 lost) |
| Requests oh-my-pi 18.12.2 sends | no `reasoning_effort` at any `--thinking` level (default, minimal to max); a top-level `enable_thinking` false at `off` and true otherwise; no temperature; 32,000 output tokens |

A stream that decodes 1.46x faster is spent on longer thinking, not on finishing: the rerun writes 32 % more tokens
per session, 17 of the 27 still run to the wall, and the resolve count does not move. The wall is a property
of how long the model thinks per turn, and that sits in a heavy tail: one turn in seven carries more than half of
the tokens. Because the scaffold names no effort, every session of the cell rendered the template default, `high`;
`--thinking` only switches thinking on or off, and on this server not even that until patch 168 (the section below). A cap per turn at 1,024 / 2,048 / 4,096 / 8,192 tokens would remove
at most 48 % / 29 % / 12 % / 3 % of the output (not applied: benchmark cells run uncapped).

Disposition: the cell stands as scored. The wire audit ran omp against `evals/swebench/capture_endpoint.py` in a
sandbox without network, one request per level, with the harness's model entry (`reasoning: true`). Open: a lower
effort set on the server (`--default-chat-template-kwargs`), since the scaffold cannot name one.


## oh-my-pi's `--thinking=off` left thinking on: the server read the switch from the template kwargs only (patch 168, 2026-12-08)

At `--thinking=off` oh-my-pi 18.12.2 sends `enable_thinking: false` at the top level of the request, next to
`chat_template_kwargs: {"preserve_thinking": true}`. SGLang v1.0.0 reads `enable_thinking` from the template kwargs
only, so that request rendered the default prompt. Receipts:
[`qwen4-35b-a3b-fp8/thinking-switch-2026-12-08/`](qwen4-35b-a3b-fp8/thinking-switch-2026-12-08/).

| Request (Qwen4, one user message, through `/v1/tokenize`) | Prompt | Thinks |
|---|---|---|
| no switch, or `chat_template_kwargs.enable_thinking: true` | 27 tokens, ends `<think>` | yes |
| top-level `enable_thinking: false`, before patch 168 | the same 27 tokens | yes |
| `chat_template_kwargs.enable_thinking: false`, or `reasoning_effort: "none"` | 28 tokens, ends `<think></think>` | no |
| top-level `enable_thinking: false`, patch 168 | the same 28 tokens | no |

A 36-instance Qwen4 cell run with `SWE_OMP_THINKING=off` before the patch carried 35,896 reasoning tokens a session
(stock on the same instances: 40,581) and resolved 16 against 15: a repeat of the stock cell, kept as its same-arm
control. Patch 168 lets the top-level false act when no effort, `thinking.type` or `reasoning.enabled` settled the
switch. Explicit template kwargs still win, and a top-level true is never written, so a server default
(`--default-chat-template-kwargs '{"enable_thinking": false}'`) keeps its meaning for a client that sends true
unasked, as oh-my-pi does. On a patched server 3 of 3 requests shaped like omp's default level still think, 3 of 3
shaped like its off level do not, and the default prompt tokenizes to the same ids as before
(`scripts/test/test_enable_thinking_request_field.py` holds the request contract).

Disposition: adopted. A cell that turns thinking off is gated on a probe that comes back without a thought, and its
sessions are checked for zero reasoning tokens in the first hour. One probe that named `reasoning_effort: "xhigh"`
in its template kwargs got HTTP 400 from a server whose default turns thinking off; the cause is not traced.


## Qwen4-35B-A3B: the two-pass loop and LoopCD decode slower and resolve no more SWE-bench instances (2026-12-09)

The looped checkpoint (patch 164, 2 passes over layers 12..27) was run plain, with LoopCD-Hidden at 0.15 (in patch
164) and with LoopCD-Logits at 0.5, written on a dev tree: the 12 coda layers run again from the first pass's state
(68 layer visits a step against 56) and the next token comes from `z_2 + w (z_2 - z_1)`. Receipts:
[`qwen4-35b-a3b-fp8/loopcd-2026-12-09/`](qwen4-35b-a3b-fp8/loopcd-2026-12-09/).

| Arm (dev tree, one stream) | Step or verify cycle | tok/s | Token pool | HumanEval / ARC of 164 |
|---|---|---|---|---|
| Stock | 15.9 ms | 63 | 399K | 161, 161 / 162, 162 |
| 2 passes | 23.6 ms | 42 | 281K | 159 / 162 |
| 2 passes + LoopCD-Hidden | 24.4 ms | 41 | 281K | 158 / 162 |
| 2 passes + LoopCD-Logits | 28.8 ms | 35 | 233K | 159 / 162 |
| Stock + MTP draft | 29.0 ms, 2.15 tokens | 57 to 80 | 328K | |
| 2 passes + MTP | 40.0 ms, 2.25 tokens | 46 to 58 | 224K | |
| 2 passes + LoopCD-Logits + MTP | 48.1 ms, 2.23 tokens | 37 to 49 | 179K | |

Gates held: serving the reference logits reproduces stock, strength 0 reproduces the 2-pass loop, and the dev tree
reproduces the live tree's greedy texts for stock, the loop and LoopCD-Hidden. 48 recorded agent turns replayed per
arm gave token ratios to stock of 0.73 (2 passes), 0.89 and 1.01 (LoopCD-Logits 0.5 and 1.0) and 1.02
(LoopCD-Hidden), against 1.11 for a second stock replay (95 % interval 0.83 to 1.49): no arm leaves the same-arm
spread.

SWE-bench Lite, the same 36 instances per cell, oh-my-pi, 4 shards, 30 minute wall:

| Cell | Resolved | Gained / lost against stock | At the wall | Mean session | Output tokens | Decode per stream |
|---|---|---|---|---|---|---|
| Stock | 15 | | 16 | 1,261 s | 45,559 | 39.6 tok/s |
| Stock repeat | 16 | 3 / 2 | 14 | 1,094 s | 41,006 | 41.1 tok/s |
| 2 passes | 15 | 4 / 4 | 21 | 1,410 s | 35,725 | 27.9 tok/s |
| Stock + MTP | 24 | 9 / 0 | 8 | 942 s | 51,217 | 57.9 tok/s |
| 2 passes + LoopCD-Logits + MTP | 16 | 3 / 2 | 23 | 1,358 s | 37,070 | 35.7 tok/s |

The loop writes about a fifth fewer tokens a session than stock and an eighth fewer than the stock repeat (25 and
24 of 36 sessions lower than stock, p 0.03 and 0.07), but each token takes 1.4 times as long, so more sessions end
at the wall and the resolve count stays at stock's. Against the same draft without the loop, LoopCD-Logits gains no
instance and loses 8 (McNemar p 0.008). These sessions are bound by decode time, and the loop spends more of it than
its shorter thinking returns.

That LoopCD cell with the draft is not a clean read of LoopCD: its 179K-token pool did not hold four sessions, 147
of its 1,208 turns re-read the whole prompt and a third of its generation time (14,459 of 44,435 s) went to those
re-reads, against 11 turns and 3 % for the draft alone (session-cache section below). The pair was run again with
that removed: 3 shards, 2 draft steps and 16 state slots with level-3 checkpoints and cost-based eviction on both
cells, and no session of either cell re-read a prompt after its first turn.

| Cell (re-run, the same 36 instances) | Token pool | Resolved | At the wall | Patches | Mean session | Output tokens | Decode per stream |
|---|---|---|---|---|---|---|---|
| Stock + MTP | 492K | 19 | 9 | 31 | 960 s | 59,613 | 68.8 tok/s |
| 2 passes + LoopCD-Logits + MTP | 243K | 16 | 13 | 27 | 1,171 s | 42,680 | 41.7 tok/s |

LoopCD-Logits gains 2 instances and loses 5 (McNemar p 0.45). On the 19 instances neither cell takes to the wall
both resolve the same 14: where time does not bind, its answers resolve nothing more. It decodes 0.61 times as
fast, takes 4 more sessions to the wall and resolves 1 of those 13. Freed of the re-reads the LoopCD cell takes 13
sessions to the wall where it took 23, and resolves 16 both times (4 instances change each way). Cell tables,
cold-turn counts and the re-run are in [`swe-pairs-2026-12-09/`](qwen4-35b-a3b-fp8/swe-pairs-2026-12-09/).

Disposition: not adopted, and the re-run does not change it: with the draft, LoopCD-Logits costs 39 % of the
decode rate and half the token pool and resolves no instance the draft alone misses once the wall is taken out.
LoopCD-Logits for Qwen4 is no patch; its diff against the live tree and its CPU test are kept with the receipts.
Patch 164 stays an opt-in candidate. LoopCD-Logits without the draft was not run on SWE-bench: it decodes slower
than the 2-pass loop that ties stock.

## Qwen4-35B-A3B: the MTP draft resolves 24 and 19 of 36 SWE-bench instances against 15 and 16 and is fastest at 2 draft steps (2026-12-09)

`QWEN4_SPEC=mtp` serves the checkpoint's own MTP head as a NEXTN draft: top-k 1, rejection sampling (the output
keeps the target's distribution), `QWEN4_MTP_STEPS` draft steps, steps + 1 tokens verified a cycle. Receipts:
[`mtp-depth-ab-2026-12-08/`](qwen4-35b-a3b-fp8/mtp-depth-ab-2026-12-08/),
[`mtp-exactness-2026-12-08/`](qwen4-35b-a3b-fp8/mtp-exactness-2026-12-08/),
[`mtp-steps-2026-12-09/`](qwen4-35b-a3b-fp8/mtp-steps-2026-12-09/),
[`mtp-hot-head-2026-12-09/`](qwen4-35b-a3b-fp8/mtp-hot-head-2026-12-09/),
[`swe-pairs-2026-12-09/`](qwen4-35b-a3b-fp8/swe-pairs-2026-12-09/).

**Against plain decode (3 steps, boots in the order plain, MTP, MTP, plain).** One stream at 35 / 7.3K / 58K / 197K
input tokens: 66.6 / 65.8 / 65.3 / 64.0 tok/s plain, 76.7 / 78.1 / 77.3 / 76.3 with the draft, and 20 runs at 197K
per arm without a slow one. This is the same-depth A/B the rule against speculative decoding at 256K depth asks
for: the draft is faster at every depth. Greedy output scored token by token on a plain server leaves the
reference's top token on 1.36 and 1.41 % of tokens with the draft against 1.36 and 1.34 % without; HumanEval is 155
to 159 of 164 over six draft runs against 157 to 161 over seven plain runs, ARC 161 or 162 on both.

**SWE-bench Lite, the same 36 instances, oh-my-pi, 4 shards (3 steps).** 24 resolved against 15: 9 gained, none
lost (McNemar p 0.004); 8 sessions at the 30 minute wall against 16, 942 s a session against 1,261 s, 57.9 tok/s a
stream against 39.6. The sessions are bound by decode time, so the draft's speed is what resolves more.

A second draft cell on the same instances (2 steps, 3 shards, the re-split session cache) resolved 19: 5 gained
and 1 lost against stock (p 0.22), 1 gained and 6 lost against the first draft cell (p 0.13). It decodes faster
(68.8 tok/s a stream) and takes as many sessions to the wall (9 against 8), but other ones: 34 % of its output
tokens sit in turns of 8,000 tokens or more against 17 % (51 such turns in 17 sessions against 28 in 13; none is a
repetition loop), while on the 22 instances both cells finish the sessions write the same 36K tokens. The two
cells differ in draft steps, shards and cache flags, and 36 instances do not separate those from the spread of one
arm: stock and its repeat already differ on 5 instances. Read together, the draft resolves 24 and 19 where plain
decode resolves 15 and 16.

**Step count (one boot per arm, both orders, live tree).**

| Measure (tok/s) | 1 step | 2 steps | 3 steps |
|---|---|---|---|
| One stream at 35 / 7.3K input tokens | 86.7 / 85.7 | 86.9 / 82.6 | 75.8 / 79.2 |
| One stream at 197K input tokens (one boot) | 85.0 | 86.8 | 80.6 |
| Per request at 1 / 2 / 4 streams | 86.2 / 69.6 / 60.5 | 91.0 / 75.1 / 64.7 | 81.7 / 71.3 / 60.6 |
| Per request at 6 / 8 streams | 53.3 / 49.6 | 51.9 / 46.9 | 46.1 / 43.9 |
| 48 recorded agent turns on 6 streams, per stream | 41.5 | 39.8 | 36.5 |
| Verify cycle, accepted tokens on agent turns | 20.3 ms, 1.85 | 24.7 ms, 2.35 | 28.7 ms, 2.46 |

A draft step costs about 4.2 ms: one more verified row (2.7 ms: the MoE and GEMV kernels grow nearly in step with
the rows) and one draft pass (1.5 ms, of which 1.0 ms is the full-vocabulary head). The second step returns 0.5 of a
token on agent turns, the third 0.1. The replay rate moves 6 % between two boots of the same count (it rises with
the tokens an arm happens to write), so 1 and 2 steps are not separable on it; 2 steps leads at 1 to 4 streams and
1 step by 3 to 6 % at 6 and 8.

**Hot-token draft head (dev tree, 1 step, both orders).** SGLang's `--speculative-token-map` cuts the draft's head
to a token list (FR-Spec). Its row indexing is wrong on a vocabulary-sharded head (two ranks hold half the
vocabulary each): the map has to be laid out as one equal block per shard, and with a map the automatic
rejection-sampling switch stays off unless passed. With both handled and a 32,768-id map covering 99.57 % of the
tokens of the agent sessions, the cycle drops 0.83 ms (4 %), the answer distribution of four T=1 prompts stays
inside the full-head repeat's own spread (chi-square 2.3 to 12.6 on 8 degrees of freedom against 3.2 to 11.8) and
accepted tokens on agent turns do not move (1.86 against 1.85). On prose the draft can no longer propose every
token: 1.67 tokens a cycle against 1.78, so one stream reads 84.6 against 86.5 tok/s at 35 tokens and 81.5
against 84.4 at 7.3K, and 2 to 8 streams read 2 to 4 % lower. Chinese, Greek and Cyrillic copies stay exact at
nearly one cycle a token.

Disposition: the draft at 2 steps is the `qwen4` preset default (`QWEN4_SPEC=0` serves plain decode,
`QWEN4_MTP_STEPS` sets the steps). Canonical sweep on the preset of that day: 84.8 / 83.8 / 83.3 / 86.1 tok/s for
one stream at 35 / 7.3K / 58K / 197K input tokens (65.3 / 64.4 / 63.2 / 59.8 without the draft on 2026-12-06) and
79 / 140 / 234 / 335 / 376 / 406 tok/s in total at 1 / 2 / 4 / 8 / 16 / 32 requests against 63 / 103 / 168 / 288 /
472 / 336. With the draft a 32-slot boot runs 12 requests at once (the draft adds state memory per running
request), so plain decode is ahead at 16. The hot-token head is no patch: a 4 % gain on agent turns against a 2
to 4 % loss elsewhere, tied to one workload's token list; its diff, test and map builder are kept with the
receipts.

## Qwen4-35B-A3B on SWE-bench Lite: thinking off ends sessions in a third of the time, ahead of thinking without the draft and level with thinking with it (2026-12-09)

Thinking was turned off for every request with the server default `--default-chat-template-kwargs
'{"enable_thinking": false}'` (oh-my-pi names no effort); each boot ran only after three probe answers came back
without a thought. The same 36 instances, oh-my-pi, 4 shards, 30 minute wall; draft cells at 3 steps. Receipts:
[`swe-pairs-2026-12-09/`](qwen4-35b-a3b-fp8/swe-pairs-2026-12-09/).

| Cell | Resolved | Gained / lost against stock | Patches | At the wall | Mean session | Turns | Output tokens |
|---|---|---|---|---|---|---|---|
| Thinking (stock) | 15 | | 22 | 16 | 1,261 s | 34 | 45,559 |
| Thinking off | 19 | 4 / 0 (p 0.13) | 36 | 3 | 443 s | 93 | 14,441 |
| Thinking off + MTP | 20 | 5 / 0 (p 0.06) | 34 | 4 | 461 s | 107 | 16,997 |
| Thinking + MTP | 24 | 9 / 0 (p 0.004) | 35 | 8 | 942 s | 46 | 51,217 |
| Thinking + MTP, second cell (2 steps, 3 shards, re-split cache) | 19 | 5 / 1 (p 0.22) | 31 | 9 | 960 s | 39 | 59,613 |

Without thinking the agent takes three times the turns at 156 tokens a turn against 1,329, nearly every session
ends by itself and every instance hands in a patch. The draft changes nothing there (1 instance lost, 2 gained,
the same session time): those sessions are not bound by decode time. The first thinking cell with the draft
resolves every instance the thinking-off draft cell resolves and 4 more (p 0.13); the second resolves 2 it misses
and misses 3 it resolves. On 36 instances thinking with the draft is not separable from thinking off with it.

Disposition: thinking stays on for the lane and the preset. Thinking off is the setting for the shortest sessions,
as a server default or per request (`enable_thinking: false`, patch 168).

## Qwen4-35B-A3B: agent sessions re-read whole prompts because half the cache memory sits in state slots; a re-split halves six-session time (2026-12-09)

Qwen4's 30 DeltaNet layers keep a recurrent state per request, and a cached prefix is reusable only up to a saved
state. Two SGLang defaults work against several long sessions on this rig. `mamba_full_memory_ratio` falls back to
0.9, so about half of the cache memory goes to state slots: with the draft at 2 steps, 60 slots (2.58 GB a rank)
against a 334K-token pool (3.50 GB); without the draft, 120 slots against 399K. A slot costs as much as 3,300 pool
tokens, and six sessions use a handful. At checkpoint level 2 a session keeps one saved state: when the pool
overflows, an idle session's tail is evicted, its state goes with it, and its next turn reads the whole prompt
again. oh-my-pi records no cache reads for this server, so a cold turn is counted as a first token after 4 s or
more. Receipts: [`qwen4-35b-a3b-fp8/session-cache-2026-12-09/`](qwen4-35b-a3b-fp8/session-cache-2026-12-09/) and
[`swe-pairs-2026-12-09/`](qwen4-35b-a3b-fp8/swe-pairs-2026-12-09/).

The 36-instance SWE-bench cells (4 shards):

| Cell | Token pool | Turns | Cold turns | Generation time in cold turns |
|---|---|---|---|---|
| Stock | 399K | 1,234 | 3 | 0.1 % |
| 2 passes | 281K | 976 | 6 | 0.3 % |
| MTP draft, 3 steps | 328K | 1,637 | 11 | 3 % |
| Thinking off | 399K | 3,330 | 30 | 10 % |
| Thinking off + MTP | 328K | 3,843 | 58 | 20 % |
| 2 passes + LoopCD-Logits + MTP | 179K | 1,208 | 147 | 33 % |

A/B on a driver (`sessions_pressure.py`): six sessions each read a 44K-token document and take 14 turns of about
1,500 new tokens, with tool waits of 1 to 3 s and two of 40 s, 394K tokens in all at the end; each turn asks for a
code from an earlier tool output (90 of 90 right in every arm). MTP at 2 steps, one boot per arm, the default and
the winner in both orders:

| Arm | State slots | Token pool | Summed session time | First-token wait p90 / max | Cold turns of 84 | Prompt tokens from cache |
|---|---|---|---|---|---|---|
| SGLang's split | 60 | 333,760 | 1,964 s, 1,879 s | 22.2 / 47.5 s, 19.9 / 37.9 s | 21, 22 | 72 %, 74 % |
| 32 slots | 32 | 425,216 | 1,009 s | 1.1 / 7.7 s | 2 | 95 % |
| 32 slots, cost-based eviction | 32 | 425,216 | 1,005 s | 1.1 / 7.7 s | 2 | 95 % |
| 32 slots, cost-based eviction, level 3 | 32 | 425,216 | 984 s, 993 s | 1.1 / 2.2 s, 1.2 / 2.6 s | 0, 0 | 97 %, 96 % |
| 24 slots, cost-based eviction | 24 | 462,912 | 985 s | 1.5 / 12.9 s | 7 | 95 % |

The server reserves 5 slots per running request, so 32 slots serve 6 requests at once and 24 serve 4: the 7 cold
turns at 24 slots are queue waits. The 2 at 32 slots are one session's second turn reading its 45K document again
with nothing cached (the turn before ended between two checkpoints) and another session queued behind it; level 3
saves a state at every prefill chunk and at the request end, and removes both. One stream decodes at 87 to 91 tok/s
in every arm.

Past the pool (58K-token documents, 478K tokens at the end, 32 slots in every arm, one boot per arm in each order):

| Arm | Summed session time | Cold turns of 84 | Whole-prompt re-reads | Prompt tokens from cache |
|---|---|---|---|---|
| Default policy | 1,942 s, 1,877 s | 17, 16 | 14, 13 | 80 %, 81 % |
| Level 3 | 1,852 s, 1,706 s | 16, 19 | 13, 11 | 82 %, 84 % |
| Level 3, cost-based eviction | 1,429 s, 1,468 s | 11, 13 | 5, 5 | 90 %, 90 % |

Cost-based eviction ranks a saved state by its last use plus the prefill it would cost to rebuild from the nearest
earlier state (SGLang's default cost fit, not tuned for Qwen4), so states that are cheap to rebuild go first and,
with level 3, a session that loses its tail usually keeps an earlier state: it re-reads part of the prompt, not
all of it.

**What a cache hit returns.** `cache_hit_consistency.py` (greedy, thinking off, three prompts near 40K tokens and
three near 165K, an identical repeat and a shared-prefix hit of each, MTP at 2 steps) compares each hit with a fresh
read and judges the difference against a second fresh read on the same boot. Boots in the order SGLang's split,
the three flags, the three flags, SGLang's split: 3 and 5 of 12 hits differed more than the two fresh reads did
under SGLang's split, 4 and 2 under the three flags. The largest first-token log-probability difference on a hit
was 1.7 to 3.6 nats, against 1.9 to 5.2 nats between two fresh reads. The flags do not change what a hit returns;
the stack's repeat noise is larger than either. The six identical repeats took 18.3 and 11.1 s summed under
SGLang's split, where 2 and 1 of them found no saved state and read the prompt again, and 4.3 and 5.0 s under the
three flags, against 109 s fresh.

With all three flags the preset (8 request slots, 42 state slots, 382K-token pool) ran the first workload in 986 s
with no cold turn (first-token wait p90 1.3 s, max 2.3 s), although the six contexts end 12K tokens past its pool.
With the draft off the same split leaves a 630K pool (991 s, no cold turn). A 32-slot boot keeps SGLang's split (60
state slots, 12 running requests, 302K pool). Capabilities passed 4 of 4 on that boot.

Disposition: the `qwen4` preset sets `--max-mamba-cache-size` to five slots per request slot plus two (up to 8
request slots; above that SGLang's split stays). `QWEN4_CACHE_SPLIT=0` restores SGLang's split;
`QWEN4_STATE_SLOTS` sets the slot count. Fewer request slots give a larger pool (`MAX_RUNNING=6`: 425K). Level-3
checkpoints and cost-based eviction win on this driver; real agent sessions have not ranked them and pay about a
second at every session start under cost-based eviction, and the preset does not set them (the 2026-12-10 section
on real sessions).

## Qwen4-35B-A3B on SWE-bench Lite: the MTP preset resolves 162 of 300 against 153 and takes 77 sessions to the wall against 118 (2026-12-10)

The preset of that day (MTP draft at 2 steps; 32 state slots, level-3 checkpoints, cost-based state eviction, a
425K-token pool) ran the 300 instances on oh-my-pi at 6 shards with the v5 harness settings, against the published
cell without the draft (SGLang's cache split, a 399K pool). Receipts:
[`swe-mtp-lane-2026-12-10/`](qwen4-35b-a3b-fp8/swe-mtp-lane-2026-12-10/).

| Cell | Resolved | At the wall (no patch) | Patches | Mean session | Output tokens | Decode per stream | Summed session time |
|---|---|---|---|---|---|---|---|
| No draft | 153 | 118 (66) | 234 | 1,178 s | 35,927 | 34.7 tok/s | 98.3 h |
| MTP preset | 162 | 77 (43) | 257 | 1,009 s | 44,093 | 49.3 tok/s | 84.2 h |

29 instances gained and 20 lost (McNemar p 0.25): 51.0 to 54.0 % is inside noise at 300 instances. What the draft
changes for certain is time: the session is shorter on 179 of 282 instances (p 1e-5), 41 fewer sessions reach the
wall and 23 more hand in a patch. A stream decodes 1.42 times as fast and writes 23 % more tokens a session, so
part of the speed goes into longer thinking instead of shorter sessions. Audit: 0 infrastructure rows, 0
git-history reads (one `git log -p --all` printed the import commit only) and no web fetch that returned anything.
On the 36 instances of the pair cells the two lanes resolve 20 and 18; with the pair cells that is 24, 19 and 20
with the draft against 15, 16 and 18 without.

**Prompt re-reads in the lane.** 255 of 10,513 turns on prompts of 12K tokens or more waited 4 s or longer for
their first token (5,430 s, 1.8 % of session time), against 48 of 9,798 without the draft (1,234 s). 225 of the 255
came within 2 s of the session's previous request, so these are not idle sessions losing their cache: thinking
stays in the history, six contexts sum past the pool, and the session that is between two requests is the one
evicted. The server log holds 182 whole-prompt re-reads (median 47,674 tokens) against 42. Every session start
also read its prompt from zero under those flags (324 cold starts of about 8.7K tokens, a median first-token
wait of 1.39 s against 0.24 s; 31 cold starts without the draft): the shared system prompt does not stay cached
between sessions. The next section: the re-reads follow pool overflow, the cold starts cost-based eviction.

Disposition: the MTP cell replaces the no-draft cell in the bake-off chart and the README, since the preset serves
the draft; the no-draft cell file stays, marked superseded.

## Qwen4-35B-A3B: on real agent sessions whole-prompt re-reads follow pool overflow; the re-split's larger pool holds up, the two extra cache flags are not ranked (2026-12-10)

The three cache flags were chosen on a driver whose six sessions share no system prompt, never end and write short
turns. The 300-instance lane then showed 182 whole-prompt re-reads and a cold start for every session under them.
The same arms on real sessions: the 36 SWE-bench instances of the pair cells on oh-my-pi at 6 shards with the v5
harness settings, MTP at 2 steps, one boot per arm in the order of the table. Real sessions differ from run to
run, so the arms did not meet the same load; the second table counts it. Receipts:
[`session-cache-lane-2026-12-10/`](qwen4-35b-a3b-fp8/session-cache-lane-2026-12-10/).

| Arm | Token pool | Resolved | At the wall | Whole-prompt re-reads | Cold turns on prompts of 12K+ tokens | First-token wait in them | Session starts without the cached system prompt | First turn, median wait | Summed session time |
|---|---|---|---|---|---|---|---|---|---|
| 32 state slots | 425K | 21 | 7 | 1 | 1 of 1,192 | 5 s | 15 of 171 | 0.33 s | 33,185 s |
| SGLang's split (60 slots) | 334K | 18 | 14 | 98 | 112 of 1,142 | 3,918 s | 15 of 146 | 0.46 s | 38,763 s |
| 32 slots, level 3, cost-based eviction | 425K | 21 | 6 | 29 | 43 of 1,332 | 859 s | 38 of 163 | 1.43 s | 36,778 s |

**Load each arm met.** `cold_bins.py` sums, at every turn, the latest prompt of each live session as a share of
the pool. The 8.7K-token system prompt counts once per session, so about 110 % is a full pool. The last row is
the first 67 minutes of a 300-instance lane with thinking off on the slots-only flags, stopped for this reason:
thinking-off sessions take 2.6 times the turns (92 against 35 at the median on the same 29 instances), two or three
of them pass 125K tokens together, and every short turn in such a stretch reads its whole prompt again.

| Arm | Turns | Arriving at 100 % of the pool or more | Cold among them | Arriving at 110 % or more | Cold among them |
|---|---|---|---|---|---|
| 32 state slots | 1,344 | 42 | 0 | 0 | |
| SGLang's split (60 slots) | 1,275 | 150 | 57 | 57 | 34 |
| 32 slots, level 3, cost-based eviction | 1,471 | 129 | 21 | 28 | 18 |
| 32 slots, thinking off (6 sessions, 67 min) | 3,665 | 483 | 99 | 81 | 66 |

**SGLang's split.** Its pool is 21 % smaller, so the same six sessions pass it far more often: 17 of 36 sessions
had repeated cold turns, a tenth of the summed session time is first-token wait on a re-read, and 7 more sessions
reach the wall. Its 3 fewer resolved instances are inside the 36-instance spread (0 gained, 3 lost, p 0.25).

**The two extra flags.** They resolve the same 21 (2 gained, 2 lost). Their 29 re-reads against 1 do not rank
them: 28 of the 29 fall in 20 minutes when the arm's sessions summed to 116 and 117 % of the pool, and the
slots-only arm's sessions never passed 110 %. Between 100 and 110 % the arm had 3 cold turns in 101; above
110 % 18 in 28, against 66 in 81 for the slots-only flags on thinking-off sessions. The driver's result under an equal overflow
(the section above: 5 whole-prompt re-reads against 13 and 14) is neither confirmed nor contradicted here. What
is the flags' own is the session start: the shared system prompt is evicted more often (38 cold starts against
15, first turn 1.43 s against 0.33 s), as in the lane, because cost-based eviction drops first what is cheapest
to rebuild. The arm's session time is 11 % above the slots-only arm's, but its sessions also wrote 11 % more
tokens. Each arm ran once.

Disposition: the `qwen4` preset keeps the state-slot re-split, whose gain is the larger pool, and does not set
`--hybrid-cache-checkpoints-level 3` or `--radix-eviction-policy state_cost` (`EXTRA_ARGS` still takes them): no
gain measured on real sessions and about a second at every session start. Six sessions with the draft sit at the
edge of the 425K pool (at the preset's 8 request slots the pool is 382K with the draft and 630K without); cache
arms on real sessions compare only at equal load.
Re-check of the preset as it boots now (8 request slots, 42 state slots, a 382K pool, level 2, LRU): capabilities
4 of 4; the six-session driver in 1,011 s with the 2 cold turns of its 32-slot row (first-token wait p90 1.0 s,
max 7.7 s) and in 1,018 s with the draft off (630K pool); a canonical sweep of 84.9 / 85.9 / 83.1 / 82.8 tok/s for
one stream at 35 / 7.3K / 58K / 197K input tokens and 84 / 132 / 233 / 347 / 376 / 412 tok/s in total at 1 / 2 / 4
/ 8 / 16 / 32 requests, inside the run spread of the sweep under three flags (84.8 / 83.8 / 83.3 / 86.1 and 79 /
140 / 234 / 335 / 376 / 406). The published sweep is the new one. The 300-instance lane cell stays as measured
under the three flags.

## Qwen4-35B-A3B on SWE-bench Lite: thinking off resolves 166 of 300 against 162 and ends sessions 37 % sooner (2026-12-11)

Full lane on the MTP preset (2 draft steps), oh-my-pi, thinking off, 4 sessions on a 468,288-token pool, paired by
instance with the thinking lane (6 sessions, 425,216-token pool). [Receipt](qwen4-35b-a3b-fp8/thinkoff-replay-dflash-2026-12-11/summary.json).

| | thinking | thinking off |
|---|---:|---:|
| resolved of 300 | 162 | **166** (25 gained, 21 lost, McNemar p = 0.66) |
| patches produced | 257 | 293 |
| sessions ended by the 30-minute wall | 82 | 53 |
| mean session time | 1,009 s | **632 s** (lower on 229 of 298) |
| mean session time, 193 instances finished by both | 671 s | 308 s |
| turns per session | 38.6 | 138.6 |
| output tokens per session | 44,093 | 23,538 |
| first-token waits on whole-prompt re-reads, share of session time | 1.8 % | 6.8 % |

- Thinking off is level on resolve rate and clearly ahead on time: the difference of four instances is inside
  the noise of one pair of lanes, the time difference is not.
- The arms did not run at equal cache load. Thinking-off sessions take 3.6 times the turns and grow to 125K to
  195K tokens, so four of them overflowed the pool where six thinking sessions rarely did (re-reads: 394 turns
  and 12,892 s against 258 turns and 5,366 s). The handicap works against thinking off only, so the tie and the
  time result stand; the size of a thinking-off lead is not measured.
- This is an experiment cell. The published Qwen4 cell stays the thinking lane.

## Qwen4-35B-A3B: at equal load, level-3 checkpoints with cost-based eviction cut replayed session time by 10 % and 19 % (2026-12-11)

The same recorded agent sessions replayed at 6 sessions on a 425,216-token pool with 32 state slots, boot order
a1 b1 b2 a2. Arm a is the state-slot re-split alone (the preset); arm b adds `--radix-eviction-policy state_cost
--hybrid-cache-checkpoints-level 3`. Every arm: 0 errors, 0 id, size or output mismatches. [Receipt](qwen4-35b-a3b-fp8/thinkoff-replay-dflash-2026-12-11/summary.json).

| trace | arm | summed session s | re-read wait s | whole-prompt re-reads | re-read tokens |
|---|---|---:|---:|---:|---:|
| thinking off, 1,896 turns | a1 / a2 | 8,441 / 8,246 | 925 / 1,057 | 28 / 35 | 2.77M / 2.59M |
| | b1 / b2 | 7,442 / 7,667 | 672 / 714 | 21 / 26 | 1.36M / 1.58M |
| thinking, 389 turns | a1 / a2 | 9,134 / 8,704 | 1,116 / 890 | 43 / 34 | 2.52M / 1.97M |
| | b1 / b2 | 7,311 / 7,055 | 643 / 593 | 16 / 12 | 0.76M / 0.70M |

Both b boots beat both a boots on both traces. This reverses the reading of the live 36-instance cells, whose arms
had not met the same load (previous section), and agrees with the synthetic driver. The preset carries
both flags again (2026-12-14). Its bare boot shows them with 42 state slots and a 382,208-token pool, passes the
capability probes, holds 24.7 ms per draft cycle, and its canonical sweep reads 87.2 / 84.6 / 83.2 / 84.5 tok/s at 35 /
7.3K / 58.5K / 197K actual input tokens against 84.9 / 85.9 / 83.1 / 82.8 without them: the flags do not move decode.

## Qwen4 MTP head of Dec 7: 5 to 8 % more tokens a cycle at 2 draft steps, 19 to 22 % at 3, the same target model (2026-12-18)

Issue #78. Qwen4's FP8 release replaced its MTP head on Dec 7 (commit `aeea6b31`, shards 31 to 33); the served copy
predates it. A tensor diff of the three shards: all 1,565 `mtp.*` tensors changed (relative RMS median 0.34, the draft
layer's own 256 experts included), and the other 2,741 tensors in them are byte-identical. Every main-model weight is
the same, and rejection sampling keeps the target's distribution, so the swap changes draft speed only.
[Receipts](qwen4-35b-a3b-fp8/mtp-head-1207-2026-12-18/).

Six boots of the preset as shipped with the head as the only difference, in the order old, new, new at 3 steps, old
at 3 steps, new, old. Per boot: 40 recorded omp turns of 24K to 126K prompt tokens, replayed as exact token ids one
request at a time, one greedy continuation of 256 tokens and one at the recorded sampling of 1,024 tokens. Accept
length per request comes from the server's verify count (`turn_accept.py`).

| Pair, same 40 turns | accepted tokens a cycle, greedy | sampled | tok/s a request, greedy | sampled | sampled turns higher / lower |
|---|---|---|---|---|---|
| new against old head, 2 steps (boots 5 and 6) | 2.59 against 2.45 (+5.5 %) | 2.53 against 2.36 (+7.0 %) | 100.3 against 95.2 | 94.9 against 88.6 | 36 / 4 |
| new against old head, 2 steps (boots 2 and 1) | 2.61 against 2.43 (+7.4 %) | 2.54 against 2.35 (+7.8 %) | boot 1 ran slow | | 40 / 0 |
| new against old head, 3 steps (boots 3 and 4) | 3.15 against 2.65 (+19 %) | 3.07 against 2.51 (+22 %) | 104.5 against 88.4 | 98.6 against 81.0 | 40 / 0 |
| control: old head, two boots (6 and 1) | 2.45 against 2.43 (+1.1 %) | 2.36 against 2.35 (+0.5 %) | | | 24 / 16 |
| control: new head, two boots (5 and 2) | 2.59 against 2.61 (-0.6 %) | 2.53 against 2.54 (-0.2 %) | 100.3 against 100.8 | 94.9 against 95.2 | 25 / 15 |

- The verify cycle takes the same time with either head (25.8 ms at 2 steps, 30.0 and 30.2 ms at 3), so tokens a
  second follow the accept length. The gain holds at every turn depth: sampled, at 2 steps, +6.1 % below 48K, +8.0 %
  at 48K to 80K and +5.9 % from 80K; at 3 steps +25 %, +24 % and +18 %.
- The paired greedy accept probe (short tasks and documents of 30K, 220K and 450K characters, thinking off) agrees:
  +6.1 % and +3.6 % pooled at 2 steps on two document sets (27 and 20 of 28 cases higher), +11.9 % at 3 steps (27).
- Steps on the new head, one request: 3 steps accepts 3.15 tokens against 2.59 to 2.61 at 2 for 4.3 ms more a cycle,
  +3.6 to 4.3 % tokens a second. The old head loses 7 % at 3 steps here (88.4 against 95.2), as on Dec 9. The Dec 9
  choice of 2 steps also weighed 6 and 8 concurrent streams, where 3 steps lost most.
- Under load (job 6500, two boots per arm in opposite orders, each boot ending with a full-speed 128-token decode):
  tok/s a request at 1 to 8 concurrent 256-token requests, the mean of four runs (spread ±0.4 to 3.6).

  | Arm | 1 | 2 | 4 | 6 | 8 | accepted a cycle, server log | step at startup |
  |---|---|---|---|---|---|---|---|
  | new head, 2 steps | 94.8 | 80.4 | 67.5 | 54.9 | 49.8 | 2.46, 2.46 | 24.3 ms |
  | old head, 2 steps | 93.8 | 78.8 | 66.0 | 52.1 | 47.8 | 2.31, 2.27 | 24.3 ms |
  | new head, 3 steps | 95.3 | 81.2 | 70.4 | 55.1 | 49.8 | 2.97, 2.94 | 28.2 ms |

  The new head at 2 steps is 1 to 5 % faster at every width and never slower. 3 steps on it accepts 20 % more for
  16 % more a cycle and ties 2 steps (within 1 % except +4 % at 4 requests). The one-request sweep at 128, 8K and
  197K prompt tokens gives 3 steps 94.0 and 93.8 against 93.7 and 93.6, 79.6 and 86.1 against 92.6 and 87.2, and 88.0
  against 90.7. A replay of 48 recorded agent turns on 6 streams totals 193 to 197 tok/s on all four new-head boots;
  its sampled outputs run 60K to 84K tokens a boot, so its per-stream rate (and the summary script's pick of 3 steps,
  which ranks on it) does not compare arms.
- Greedy text cannot vouch for the target on this server: two boots of the same head write the same 256 greedy
  tokens on 2 and 3 of 40 turns, and the two heads on 1 to 3 of 40. That the output is unchanged rests on the tensor
  diff and on rejection sampling. Capabilities passed 4 of 4 with each head.
- Boot 1 passed the startup step check (24.3 ms a cycle) and fell into the slow decode state (#65) about 45 s later,
  under one short request. It stayed there for its 25 minutes of probes (47 to 50 ms a cycle). Its accept lengths
  match the other old-head boot; its speeds are left out.
- The merged #76 adapter build is re-made on the new shards (`merge_lora.py`, unchanged). Against the first merged
  build only the 1,565 `mtp.*` tensors differ; against the new-head copy, only the 40 merged attention weights.

- **Adopted on this rig (owner approved).** The served copy took the three Dec 7 shards as hard links of the verified
  ones (`swap_head.sh`); the first head stays bootable as a sibling directory. The preset's model path is unchanged,
  so it matches a fresh download of the release. One boot of the preset as shipped: model path and 2 steps confirmed,
  capabilities 4/4, 128-token decode 93.6 tok/s. On the 40 turns it accepts 2.55 tokens a cycle sampled (2.60
  greedy), against 2.36 for the old-head boot (37 of 40 turns higher) and 2.53 for the new-head boot of the A/B
  (20 / 19). Receipts: `mtp-head-1207-2026-12-18/preset-gate/`.
- **README row re-measured** with the canonical sweep settings (decode_ab, 5 runs, 80 tokens, the preset as
  shipped): 101.7 / 97.9 / 97.7 / 93.6 tok/s at 34 / 7.3K / 58K / 197K input tokens, against 84.9 / 85.9 / 83.1 /
  82.8 for the first head on Dec 10. The no-draft control the same day and tree reads 68.8 / 67.9 / 67.3 / 65.9, so
  the draft is 1.48x at short input and 1.42x at 197K. The gain over Dec 10 is the head plus every tree and preset
  change since (the 4-queue default among them); this pair does not split them. Receipts:
  `mtp-head-1207-2026-12-18/readme-row/`.

**Disposition.** Adopted (#78): the `qwen4` preset drafts with the Dec 7 head at 2 steps; 3 steps gains nothing
measurable under load or at depth. Qwen4 cells measured before Dec 19 ran on the first head. Not measured: the new
head on an agent lane.

## Qwen4 omp adapter, merged: 211 of 300 against 198 for the base at the same effort, on 0.44x the output (2026-12-18)

Issue #76. `harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview`, a rank-32 LoRA on the attention projections of the
ten full-attention layers. The FP8 checkpoint keeps those 40 matrices in bf16, byte-identical to the upstream base,
so the adapter was merged into them directly (`W + 2 B A`, rounded to bf16) with no requantization.
[Receipts](quality/qwen4-omp-lora-2026-12-17/).

| cell (SWE-bench Lite, omp, 4 sessions, MTP at 2 steps, server default effort `xhigh`) | resolved of 300 | hard 68 | other 232 | at the wall | empty patches | median session | median output tokens / session | median turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 198 | 44 | 154 | 39 | 15 | 747 s | 41,196 | 39 |
| merged adapter | 211 | 54 | 157 | 6 | 1 | 326 s | 17,932 | 26 |

- Counts include `sphinx-8721`, which both builds resolve once scored on its Hub image (#74; the receipts keep the
  counts as first scored, 210 and 197). Paired over 300: 24 instances resolved only by the adapter build, 11 only by the base (sign test p 0.041). The
  gain sits in the hard set (15 / 5, p 0.041); on the other 232 the builds tie (9 / 6, p 0.61). Of the 39 sessions
  the base ended at the wall, the base resolved 11 and the adapter build 23.
- Output per session is 0.44x and decode speed is the same (61.0 against 61.5 tok/s per request second), so the
  gain is shorter sessions, which the wall then stops cutting off. The 232-instance lane took 6 h 40 min with the
  adapter against 12 h 55 min for the base.
- Effort alone is not it: the base at `xhigh` against the earlier base cell at `high` reads 44 against 39 on the
  hard set (14 / 9 discordant, p 0.41; that pair also spans the context-overflow patch).
- **Benchmark recall.** The adapter's card does not name its training tasks, so overlap with SWE-bench Lite cannot be
  ruled out from the card. The sessions show no sign of it (`recall_scan.py`). Both builds reason about "the gold
  patch" (the recall habit seen on qwen38). The adapter does it less: 4,384 recall phrases in 249 sessions against
  8,184 in 271, and 111 searches for a cached dataset against 230. The 24 instances only the adapter resolves
  reproduce 0.28 of the gold patch's added lines, against 0.47 on the 186 both resolved as first scored. Patches identical to the
  gold, among those 186, are 16 adapter-only against 8 base-only (p 0.15), with similar patch sizes.
- **A replay of single recorded turns did not predict this.** On 24 stalled turns taken from base sessions the two
  builds ran to the output limit equally often (17 and 20 of 72) and thought equally long. The difference shows
  only over whole sessions.
- The merge rounds a small delta (0.07 to 0.17 % of the weight norm, about one bf16 step; cosine of the stored
  delta with the exact one 0.61 to 0.86). The behaviour survived it.
- Both builds draft with the first MTP head (#78); the adapter touches no tensor the Dec 7 head replaced, and a
  re-merge on the Dec 7 shards differs from this build in the `mtp.*` tensors only.

**Disposition.** Not adopted and not published (owner decision): adapters and fine-tunes like this are trained here
from scratch, and a third-party one is a comparison input only. The result is the evidence for training our own,
starting with Qwen4 and Inkling-2-Mini (#80). One 300-instance pair at p 0.041, with all of the resolve gain on the
hard set; the time and output savings hold on both sets. Not measured: the adapter at effort `high`, a runtime LoRA
with the unrounded delta, a repeat pair.

## Qwen3.6 MTP draft: doubles `qwen36-27b`, and on `qwen36-moe` wins to about 107K to 176K and loses past that (2026-12-17)

Issue #51. FP8 builds, the checkpoint's own MTP head through upstream NEXTN, no source change. One request, greedy,
tok/s by input tokens; medians of two boots where two ran.
Receipts: [gate 1](profiling/qwen36-mtp-2026-12-16/gate1/), [gate 2](profiling/qwen36-mtp-2026-12-16/gate2/).

| `qwen36-moe` | 24 | 7.3K | 52K | 107K | 176K | 223K | pool, tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 40.0 | 39.5 | 38.5 | 37.4 | 38.3 | 37.7 | 1,538,527 |
| 2 steps | 75.6 | 69.0 | 54.3 | 42.2 | 35.3 | 28.6 | 1,130,886 |
| 3 steps | 84.3 | 69.3 | 59.9 | 46.3 | 39.3 | 35.5 | 1,105,734 |

| `qwen36-27b` | 24 | 7.3K | 52K | 107K | pool, tokens | memory fraction |
|---|---:|---:|---:|---:|---:|---:|
| plain | 17.4 | 17.3 | 16.9 | 16.5 | 279,787 | 0.85 |
| 2 steps | 32.9 | 34.2 | 27.3 | 25.3 | 171,725 | 0.91 |

- **`qwen36-moe`: the gain shrinks with depth and turns into a loss.** The verify pass re-reads the context for
  every drafted token, so 2 steps is 1.9x at 24 tokens, 1.13x at 107K and 0.76x at 223K; 3 steps holds a little
  longer (1.03x at 176K, 0.94x at 223K, with single runs down to 28 tok/s). The preset's target is one user at
  256K, so its default stays plain.
- **`qwen36-27b`: 1.5x to 2x at every depth it can reach,** but the draft's weights are charged to the pool budget:
  at the preset's fraction 2 steps leave a 48,307-token pool, so the draft mode runs at 0.91 with a 171,725-token
  pool and 1.9 GiB free per card after decode. That is a smaller context than the preset serves today.
- Quality on `qwen36-moe` (plain / 2 steps / 3 steps): HumanEval 157 / 158 / 157 of 164, ARC 158 of 164 on all
  three, needle grid to 210K 11 / 12 / 11 of 12 (the same cell misses on plain and 3 steps, and repeats on a second
  boot). Not run on `qwen36-27b` with the draft.
- Turn cache: 0 whole-prompt re-reads in 30 turns on each of the nine boots, draft or plain. That also covers the
  FP8 `qwen36-moe` row the turn-shape probe of issue #69 was missing.
- 0 faults, 0 tracebacks, 0 serving-time compiles on the nine boots.

**Disposition.** Opt-in on both presets: `QWEN36_MTP_STEPS=1|2|3` with the FP8 build
(`tests/test_qwen36_mtp_optin.sh`); on `qwen36-27b` it also sets fraction 0.91 and a 163,840-token context. Defaults
unchanged. Whether `qwen36-27b` trades its context for the draft by default is an owner decision. Not measured:
agentic quality with the draft on either preset, the draft at several sessions, `qwen36-27b` at 1 or 3 steps past
7.3K.

## `qwen36-moe` at three request slots: six replayed sessions finish in 3,120 to 3,248 s against 5,185 and 5,442 (2026-12-16)

Issue #69. FP8 build; the six recorded agent sessions (510 turns, 32.8M prompt tokens) replayed three at a time from
an empty cache. "As shipped" declares 8 request slots on 8 state slots, which the server caps to one running request;
the other arm is `--max-running 3` with 17 state slots. Six boots.
[Receipts](profiling/qwen36-moe-sessions-2026-12-16/).

| arm | boot | wall | summed session time | first token: median / p90 / max | deep turns waiting 4 s or more | from cache | token pool |
|---|---|---:|---:|---|---:|---:|---:|
| as shipped | 1 | 2,356 s | 5,442 s | 4.94 / 10.85 / 24.7 s | 268 of 485 | 98.9 % | 1,538,527 |
| as shipped | 4 | 2,241 s | 5,185 s | 4.64 / 10.41 / 23.3 s | 264 of 485 | 98.9 % | 1,538,527 |
| three slots | 2 | 1,660 s | 3,248 s | 0.22 / 0.40 / 4.4 s | 1 of 485 | 98.9 % | 1,425,343 |
| three slots | 5 | 1,595 s | 3,145 s | 0.21 / 0.41 / 4.4 s | 1 of 485 | 98.9 % | 1,425,343 |
| three slots | 6 | 1,582 s | 3,120 s | 0.21 / 0.41 / 4.5 s | 2 of 485 | 98.9 % | 1,425,343 |

- **The shipped preset loses its time in the queue, not in the cache.** Both arms serve 98.9 % of prompt tokens from
  the cache with 0 whole-prompt re-reads; with one running request more than half of the deep turns wait 4 s or more
  behind another session.
- One request costs nothing: 40.0 / 39.5 / 38.6 tok/s at 24 / 7.3K / 52K input tokens at three slots against
  40.0 / 39.6 / 38.6 as shipped. Capabilities 5/5 on both. 0 request errors on the five boots.
- **Boot 3 (three slots) is not a result.** Two minutes into its replay the server stalled, with no kernel message
  until its own all-reduce timeout 10 minutes later, then a `REMOVE_QUEUE` timeout on the second card and two resets;
  461 of 510 turns failed. The two repeat boots ran the same replay clean, one of them through 12 queue evictions and
  the other with none. The stall is recorded under issue #64 ([receipt](validation/gpu-stall-2026-12-16.json)).

**Disposition.** `--max-running 2` to `4` on `qwen36-moe` now sets five state slots per request slot plus two
(`tests/test_qwen36_moe_state_slots.sh`); before, the option was capped to one running request like the default. The
preset default stays as shipped: whether it takes three slots is an owner decision, as on `qwen38`. Not measured:
two or four slots on the replay, the AWQ build, more than six sessions.

## Qwen4 thinking off: inside a tool-call cycle the FP8 build repeats as often as the M4's 4-bit build (2026-12-16)

Issue #72. With thinking off the M4 rig's lane cycles in 7 of 26 sessions on `mlx-community/Qwen4-35B-A3B-4bit`
against 1 of 26 here on FP8 (paired on the instance, exact McNemar p 0.07). Their probe (`probe_cycle_break.py`
in the M4 repository) rebuilds the request oh-my-pi sent at a turn inside the cycle of six of their sessions and
samples the next turn 8 times in four forms. Run here on the `qwen4` preset as shipped (FP8, MTP draft at 2 steps,
4 request slots), with omp's own fields: a top-level `enable_thinking: false` and no sampling fields, so the
generation config decodes (temperature 1.0, top-p 0.95, top-k 20), as in the lane.
Receipts: [`quality/qwen4-cycle-probe-2026-12-16/`](quality/qwen4-cycle-probe-2026-12-16/).

Next turn of 48 samples (six sessions, eight each): the cycle's call again / another call / no call.

| Form of the conversation | FP8, cut 3 laps in | FP8, cut 12 laps in | M4 4-bit, 3 laps in: the cycle's call again |
|---|:-:|:-:|:-:|
| as sent | 44 / 4 / 0 | 46 / 2 / 0 | 44 |
| an interrupt appended after the last tool result | 7 / 34 / 7 | 14 / 28 / 6 | 7 |
| the cycle's first lap, then the interrupt | 7 / 35 / 6 | 6 / 33 / 9 | not reported |
| the first lap only | 31 / 15 / 2 | 34 / 13 / 1 | 29 |

- **The conversation carries the loop, not the build.** As sent, FP8 makes the cycle's call again in 44 of 48 samples,
  the count the 4-bit build shows on the same six conversations, and in 46 of 48 twelve laps in.
- **The entry rate is the same too.** With only the first lap in the context FP8 starts the second lap in 31 and 34
  of 48 samples (4-bit: 29). What differs between the rigs is therefore upstream of the first lap, how often a
  session writes one, or it is the spread of 26 sessions (p 0.07).
- **An appended interrupt changes the next turn** in 41 of 48 samples three laps in and 34 of 48 twelve laps in.
  The M4's live cell found that it buys one turn while the repeated laps stay in the context.
- The thinking-off gate read 0 reasoning characters on the served model, all 192 samples of each run were
  classified, 0 GPU faults. The M4's summary splits "another call" into a near-copy of the cycle's call and a
  different step; that split needs their newer tool, and the receipts carry every sampled call for it.
- **Disposition.** Nothing to change in the FP8 build or the preset. Thinking stays on in the published cell: the
  longest cycle in 736 thinking sessions here is 4 turns.

## nemotron-omni re-read its whole prompt on every turn on v1.0.0; `no_buffer` at checkpoint level 3 restores the chunk-boundary hits (2026-12-16)

Issue #69. `scripts/bench/branch_turn_probe.py` on the preset as shipped (`--mamba-radix-cache-strategy no_buffer`,
SGLang's checkpoint level 2): six turns per arm on a 43K-token first message, turns that append, branch or repeat,
48 tokens or 768 tokens long. The server reported 0 cached tokens on every turn of every arm, on three boots.
Receipts: [`profiling/nemotron-omni-turns-2026-12-16/`](profiling/nemotron-omni-turns-2026-12-16/).

- **Why.** In November `no_buffer` kept a state at every prefill chunk boundary and a turn cost 0.67 s at 52K. On
  v1.0.0 a running request below checkpoint level 3 publishes a state only at its branching point
  (`MambaComponent._defers_checkpoint`; a sliding-window model is exempt). `no_buffer` then donates one state at the
  end of prompt plus output. A turn can name that state only if its history renders to exactly those tokens: the
  consistency probe's follow-up (thinking off) does and is served in 0.7 to 2.0 s at 70K against 8 s fresh; a
  client that drops the reasoning, a branch and a repeat do not.
- **Level 3 publishes a state per prefill chunk.** Boots in the order A B C B A: A as shipped, B `no_buffer` with
  `--hybrid-cache-checkpoints-level 3`, C `MAMBA_CACHE_STRATEGY=extra_buffer`
  ([receipts](profiling/nemotron-omni-turns-2026-12-16/level3/)).

| | A: as shipped | B: `no_buffer`, level 3 | C: `extra_buffer` |
|---|---:|---:|---:|
| turns that re-read the whole prompt at 43K, five shapes of six turns | 30 of 30 and 30 of 30 | 0 of 30 and 0 of 30 | 0 of 30 |
| first token on those turns | 4.05 to 4.19 s | 0.28 to 0.43 s | 0.05 to 0.14 s |
| cached tokens of the 43,05x-token prefix | 0 | 40,960 | 43,008 and up |
| first token at a 157,754-token prefix, append / branch after 768 tokens | not run (a cold read is 23.2 s) | 0.75 to 0.80 / 0.69 to 0.71 s | 0.29 to 0.34 / 0.28 to 0.30 s |
| one request at 28 / 7.4K / 52K / 177K input tokens, tok/s | 90.1 / 89.0 / 86.1 / 81.5 and 90.1 / 89.2 / 86.3 / 81.6 | 90.0 / 88.8 / 87.0 / 82.4 and 90.1 / 89.4 / 87.0 / 82.3 | 88.8 / 87.4 / 85.7 / 80.4 |
| `cache_hit_consistency.py`: identical repeats that leave the fresh text, of 6 | 0 | 0 | 3 (at character 1, 1 and 15) |
| the same: follow-up turns that leave the fresh text, of 6 | 6 | 6, the same cells at the same characters | 5 |
| the same: largest first-token logprob shift, repeat / follow-up | 0.0 / 3.4 | 0.0 / 3.4 | 4.0 / 3.75 |
| repeated greedy request, texts over three runs at 7.4K / 52K / 177K | 1 / 1 / 1 | 1 / 1 / 1 | 2 / 2 / 2 |
| cached states of 190 slots after the 43K turns | 42 and 37 | 176 and 166 | 36 |
| VRAM in use after the 43K turns, MiB per card | 29,424 and 29,406 | 29,462 and 29,412 | 29,473 |

- **B reads like the control wherever a state is restored.** The consistency probe gives the same twelve numbers on
  A and B: a repeat resumed from a chunk state matches the fresh text to its end with a first-token shift of 0.0,
  and the follow-up cells leave the fresh text at the same characters with the same shifts (the control restores a
  state on that turn too). At 52K and 177K the 128 forced tokens of `decode_ab` hash differently on A and B with
  the same visible answer: the difference is in the filler written after the natural stop (`ignore_eos`), one text
  per arm on both boots.
- **C is still the worst restored-state class.** Identical repeats leave the fresh text from the first character
  in two cells and repeated greedy requests change their text. Its turns are the fastest (the state grid is 64
  tokens, B re-reads up to one 4,096-token chunk), and one request decodes 1.3 to 1.6 % slower.
- **State slots.** Level 3 keeps one state per chunk: 176 of 190 slots after five 43K sessions. The 158K turns that
  followed took the cache past its slots and were served from evictions with 0 errors (115 cached states at the
  end). Capabilities 5 of 5 on every arm, 0 faults.

### Six concurrent sessions with the state cache full, boots in the order level 2, 3, 3, 2

`sessions_pressure.py`: six tool-using sessions of 14 turns on 40K-token first messages (345K prompt tokens at the
end), answers checked, 1,024 output tokens at most; seed 1, then seed 2 on the same boot, which needs the slots the
first run filled ([receipts](profiling/nemotron-omni-turns-2026-12-16/sessions/)).

| | level 2 (as shipped) | level 3 |
|---|---:|---:|
| session time summed, seed 1 / seed 2 | 2,944 / 2,899 s and 2,866 / 2,918 s | 1,126 / 1,166 s and 1,082 / 1,201 s |
| wall for the six sessions | 511 / 537 s and 519 / 567 s | 209 / 224 s and 210 / 217 s |
| first token, median | 10.4 / 8.4 s and 9.8 / 7.1 s | 0.56 / 0.52 s and 0.51 / 0.54 s |
| first token, 90th percentile | 18.3 / 16.6 s and 17.3 / 13.6 s | 0.86 / 1.03 s and 1.02 / 0.83 s |
| prompt tokens served from the cache | 0 % | 93.2 / 93.3 % and 93.4 / 93.2 % |
| turns with nothing cached, of 84 | 83 / 83 and 84 / 84 | 0 / 0 and 0 / 0 |
| answers correct, of 90 | 81 / 71 and 81 / 65 | 79 / 75 and 84 / 72 |
| cached states of 190 slots after each run | 92 / 182 | 190 / 190 |
| VRAM in use, MiB per card | 29,402 to 29,408 | 29,406 to 29,410 |

The second run on a level-3 boot starts with no free state slot and still reads 0 turns cold: the cache evicts the
first run's states. 0 request errors, 0 faults and 0 tracebacks on the four boots.

**Disposition.** The `nemotron-omni` preset adds `--hybrid-cache-checkpoints-level 3` to its `no_buffer` default
(`tests/test_nemotron_checkpoint_level.sh`). `MAMBA_CACHE_STRATEGY=extra_buffer` keeps SGLang's level and stays
opt-in; an `EXTRA_ARGS` level wins. Not measured: more than six concurrent sessions, or concurrent sessions past
58K tokens each. The other recurrent-state presets run `extra_buffer` (0 of 30 re-reads on this model) or already
set level 3 (`qwen4`, `inkling2` at up to 4 slots).

### The same probe on the other recurrent-state presets: 0 re-reads in 120 turns

One boot each of the presets as shipped, the same five turn shapes (append, append after 768 output tokens, branch,
branch after 768 tokens, repeat), six turns a shape on a 43K-token first message.
[Receipts](profiling/extra-buffer-turns-2026-12-16/).

| preset | build served | strategy | whole-prompt re-reads | first token on a turn | cold read of the prompt |
|---|---|---|---:|---:|---:|
| `qwen38` | FP8 | `extra_buffer` | 0 of 30 | 0.10 to 0.60 s | 16.3 to 16.6 s |
| `qwen36-27b` | FP8 | `extra_buffer` | 0 of 30 | 0.13 to 0.28 s | 28.6 to 28.7 s |
| `qwen36-moe` | AWQ | `extra_buffer` | 0 of 30 | 0.07 to 0.17 s | 8.0 to 8.4 s |
| `qwen4` | FP8 | `extra_buffer`, level 3 | 0 of 30 | 0.07 to 0.22 s | 7.1 to 7.3 s |

Every turn was served at least 42,816 of its prefix tokens from the cache. 0 faults, 0 tracebacks. `qwen36-moe`
booted its default build on this host, the AWQ one; its FP8 build runs the same probe in the MTP gate of issue #51.
The v1.0.0 cache regression was `nemotron-omni`'s alone.

## Inkling at production flags runs with 0.3 GiB of device memory free or less; memory fraction 0.82 leaves 1 GiB at equal throughput (2026-12-16)

Issue #46: card 03:00.0 hung while extra graphs were captured with 0.40 GiB free. `SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=64`
makes the server log every kernel that loads after serving starts, with the free device memory at that moment.
Receipts: [`profiling/inkling2-late-loads-2026-12-16/`](profiling/inkling2-late-loads-2026-12-16/).

**Which kernels load late.** 35 distinct kernels load after the server reports ready, on the `inkling2` preset and
at production flags alike: 24 in the server's own warmup, 10 with the first capability probes (nine sampling
kernels and `_ink2_expert_gemm`), 1 (`_sconv_prefill_kernel`) with the first long prefill. A load does not set the
floor: free memory falls with the first deep stream (1.33 to 0.28 GiB over one stream to 62K input tokens) and the
58 loads after it all read 0.28 GiB. The preset (4 slots) ends at 3.74 GiB.

**Headroom at production flags** (32 slots, decode graphs at 20 batch sizes, LoopCD, `--swa-full-tokens-ratio 0.25
--strip-thinking-cache`), one boot per arm, the same probes in the same order:

| | as run | fraction 0.82 | 10 graph sizes | both |
|---|---:|---:|---:|---:|
| pool, tokens | 323,640 | 303,074 | 323,640 | 303,074 |
| free after graph capture, GB | 2.13 | 3.17 | 2.18 | 3.22 |
| least free at a kernel load after boot / capabilities / one 62K stream / ten concurrency levels, GiB | 1.38 / 1.33 / 0.28 / 0.28 | 2.42 / 2.37 / 1.02 / 0.96 | 1.45 / 1.39 / 0.11 / 0.11 | 2.49 / 2.43 / 1.08 / 1.02 |
| free at the end, MiB per card of 32,624 | 480 / 63 | 985 / 985 | 216 / 128 | 1,194 / 1,194 |
| one request at 27 / 8.8K / 62K input tokens, tok/s | 74.0 / 126.0 / 111.4 | 73.9 / 126.1 / 111.9 | 73.6 / 125.9 / 111.8 | 73.8 / 126.2 / 112.0 |
| 1 / 4 / 8 / 16 / 32 requests, answer rows, tok/s | 84 / 165 / 284 / 453 / 661 | 85 / 167 / 283 / 452 / 659 | 84 / 167 / 284 / 453 / 661 | 84 / 167 / 284 / 453 / 661 |
| 5 / 10 / 20 / 28 requests, answer rows, tok/s | 204 / 332 / 497 / 611 | 204 / 331 / 496 / 614 | 187 / 297 / 439 / 552 | 188 / 293 / 441 / 549 |
| cold prefill of 144,188 tokens, s | 80.3 | 80.4 | 80.4 | 80.3 |

- **The configuration as run ends below the level of the hang.** The load log samples free memory only when a kernel
  loads; the driver's own counter at the end of the arm reads 63 MiB free on one card.
- **Memory fraction 0.82** gives back 0.7 to 1.0 GiB at every stage for 20,566 pool tokens (6.4 %). Decode, all ten
  concurrency levels and the cold prefill are equal.
- **Fewer graph sizes are not a lever.** Ten sizes instead of twenty free 0.05 GB at capture and cost 8 to 12 % at
  the batch sizes that fall between two captured sizes.
- Needle at 144,188 tokens found and capabilities 4 of 5 on every arm (the video probe is refused by the model's
  renderer), 0 faults.
- **Disposition.** The production start script runs memory fraction 0.82 (the owner's decision; the script lives
  outside this repository). The `inkling2` preset keeps 0.85: at 4 slots it ends at 3.74 GiB. `scripts/check_headroom.sh`
  reads the driver's counters and exits 1 when a card has under 768 MiB free; run it once a server has served a
  long request. A kernel preload would not move the floor and no load compiled slowly, so none is added.

## Head-of-line blocking: a second request's prefill stops a long user's stream for its whole length; laguna decode graphs up to 8 (2026-12-16)

Issue #33 (R97-O). `scripts/bench/hol_probe.py`: client A streams a turn on a cached prefix, client B arrives after
A's 48th stream event; B is a one-line chat request or a cold prompt. Three runs per case, greedy, presets as
shipped. Receipts: [`profiling/hol-probe-2026-12-16/`](profiling/hol-probe-2026-12-16/).

| preset | A's cached prefix | B | B's first token, alone / beside A | A's longest gap | A while both decode (alone) |
|---|---:|---|---:|---:|---:|
| laguna | 157,768 | 71 tokens | 0.07 / 0.07 s | 0.10 to 0.11 s | 19.8 events/s (57.6) |
| laguna | 157,768 | cold 7,420 | 0.79 / 0.78 s | 0.82 s | 19.6 to 20.2 |
| laguna | 157,768 | cold 36,818 | 7.22 / 7.24 s | 7.23 to 7.24 s | 18.2 to 19.6 |
| inkling2 | 188,281 | 39 tokens | 0.18 / 0.17 s | 0.14 s | 21.2 events/s (26.2) |
| inkling2 | 188,281 | cold 8,806 | 3.03 / 3.03 s | 2.99 to 3.00 s | 21.8 to 22.2 |
| inkling2 | 188,281 | cold 43,898 | 16.19 / 16.21 s | 16.13 to 16.14 s | 20.9 |

- **A's stream stops for B's whole prefill and for nothing else.** The scheduler runs a waiting prefill ahead of
  decode, chunk after chunk. B loses nothing: its first token arrives at the same time alone and beside A.
- **The experiment's hypothesis does not hold.** The stall follows the size of the other request's prompt, not A's
  own prefix walk; a one-line request costs A a tenth of a second. A's own cache-hit turn starts in 0.25 to 0.31 s
  at 157,768 cached tokens on laguna.
- **`--enable-mixed-chunk` is not a fix** (laguna, decode graphs to 8). A keeps moving through a 36,820-token
  prefill at 1.1 to 1.2 events/s (longest gap 1.5 s against 7.2 s), but its stall adds up to 9.9 s against 7.3 s, B's
  first token moves from 7.2 to 10.0 s, and a one-line request alone waits 0.34 s for its first token against
  0.07 s. Concurrent decode is unchanged. Rejected.

**laguna decode graphs.** The preset captured a decode graph for one request only, the shape flint had. Four boots in
the order 1, 8, 8, 1 (`--cuda-graph-max-bs-decode`), each with `decode_ab` at four depths (thinking off,
`ignore_eos`, 3 runs) and one `concurrent_decode` pass.

| | graph for 1 request | graphs to 8 |
|---|---:|---:|
| pool, tokens | 994,870 | 994,870 |
| VRAM in use at boot, MiB per card | 28,594 | 28,633 |
| one request at 62 / 7.4K / 52K / 177K input tokens, tok/s | 70.8 / 69.0 / 64.9 / 56.1 | 70.8 / 68.6 / 64.7 / 56.1 |
| 2 / 4 / 8 requests, total tok/s | 41 / 82 / 165 | 128 / 226 / 383 |
| A while a one-line request decodes beside it, events/s | 19.8 of 57.6 | 53.4 of 57.3 |

- Two overlapping requests on the one-request graph decode at 20.6 tok/s each: 41 tok/s together against 70 for one.
- One request reads 0.1 to 0.5 % lower with graphs to 8, the same sign in both boot orders.
- Greedy text is identical across all four boots at every depth (one hash per depth over 12 runs). Capabilities are
  equal: 3 of 5, the image and video probes are refused by a text-only model.
- 16 requests read the same as 8 (384 tok/s): the preset has 8 slots.
- **Disposition.** The `laguna` preset now captures graphs up to its slot count, 8 at most. An `EXTRA_ARGS`
  `--cuda-graph-max-bs-decode N` still wins. The prefill stall is unchanged by it (7.2 s for 36,820 tokens).
- **Overlap schedule: faster, and it changes the text of a cached request; the preset keeps it off.** Four boots
  in the order off, on, on, off with graphs to 8 ([receipts](profiling/hol-probe-2026-12-16/laguna-overlap/)):

  | | overlap off (preset) | overlap on |
  |---|---:|---:|
  | one request at 62 / 7.4K / 52K / 177K input tokens, tok/s | 68.4 / 67.1 / 63.1 / 53.2 and 71.1 / 69.1 / 64.9 / 56.3 | 73.6 / 71.4 / 66.9 / 57.8 and 74.4 / 72.1 / 67.5 / 58.0 |
  | 2 / 4 / 8 requests, total tok/s | 125 / 218 / 375 and 128 / 226 / 384 | 132 / 231 / 392 and 133 / 232 / 393 |
  | A's longest gap while a one-line request runs beside it, ms | 71 to 75 | 67 to 68 |
  | VRAM in use after the probes, MiB per card | 29,212 to 29,214 | 29,210 |
  | repeated greedy request, texts over the runs of one prompt | 1 at every depth | 2 at every depth |

  - Against the better off boot overlap is +3 to +5 % at one request and +2 % at 8. The first off boot, straight
    after a 32-slot job, read 4 to 5 % under the fourth.
  - With overlap on, the first run of a prompt (20 new tokens on a 42-token cached prefix at the short depth,
    nearly the whole prompt at the others) writes the preset's text, and every repeat (1 new token on the cached
    prompt) writes another text, the same one on both boots. With overlap off all runs agree. The prefill batches
    report the same new and cached token counts in both arms.
  - `cache_hit_consistency.py`, six cells at 10K and 70K prompt tokens: an identical repeat matches the fresh text
    to its end in 6 of 6 cells with overlap off and in 3 of 6 with it on (it leaves the fresh text after 78, 144
    and 432 characters). The first token's logprob shift between hit and fresh is the same in both arms (0.56 to
    3.0), so the difference appears during decode. A follow-up turn on cached history leaves the fresh text in 5
    of 6 cells in both arms; that is the preset's baseline.
  - Three levers do not carry it, each on a boot with overlap on: the serial extend kernel for the cached-turn
    prefix walk (`EXTEND_SPLITKV_MAX=0`), no graphs (`DISABLE_CUDA_GRAPH=1`) and a bf16 KV cache
    (`KV_DTYPE=bf16`) all show the same split between the first run and the repeats. The cause is not found.
  - **Disposition.** Not adopted. `ENABLE_OVERLAP_SCHEDULE=1` still opts in.

**north-mini decode graphs.** The preset had the same one-request graph. The same gate, four boots in the order 1,
8, 8, 1. [Receipts](profiling/hol-probe-2026-12-16/north-mini-graphs/).

| | graph for 1 request | graphs to 8 |
|---|---:|---:|
| pool, tokens | 1,558,763 | 1,558,763 |
| VRAM in use at boot, MiB per card | 28,925 | 28,988 |
| one request at 128 / 7.4K / 52K / 176K input tokens, tok/s | 68.0 / 63.2 / 62.3 / 55.9 and 68.1 / 64.7 / 62.5 / 56.1 | 68.1 / 64.8 / 61.9 / 56.1 and 68.0 / 64.5 / 62.3 / 56.1 |
| 2 / 4 / 8 requests, total tok/s | 48 / 83 / 191 and 48 / 96 / 193 | 121 / 218 / 382 and 121 / 218 / 381 |

- Two overlapping requests on the one-request graph decode at 24.2 tok/s each: 48 tok/s together against 67 for one.
- Greedy text is identical across all four boots at every depth (one hash per depth over 12 runs), and the
  concurrent rows wrote the same number of characters on every boot at 1 to 8 requests. Capabilities are equal: 3 of
  5, the image and video probes are refused by a text-only model. 0 faults.
- 16 requests read the same as 8 (384 tok/s): the preset has 8 slots.
- **Disposition.** The `north-mini` preset now captures graphs up to its slot count, 8 at most. An `EXTRA_ARGS`
  `--cuda-graph-max-bs-decode N` still wins.

**Turns that branch or are cut off.** inkling2 re-read its whole 188,281-token prefix on 6 of A's 12 turns in the
probe above (97.5 s to the first token against 0.54 s); laguna hit the cache on 12 of 12. Each of those turns
replaced the last user message of the same cached conversation after a turn the client had cut off.
`scripts/bench/branch_turn_probe.py` runs sessions whose turns append, branch or repeat, each completed (48 tokens)
or cut off after 16 stream events, six turns on a first message of 43K to 51K tokens:

| boot | re-reads, five arms of six turns | first token on a cached turn |
|---|---:|---:|
| inkling2 as shipped | 0 of 30 | 0.13 to 0.28 s |
| inkling2, two recurrent-state checkpoints per path | 0 of 30 | 0.13 to 0.27 s |
| inkling2, `--hybrid-cache-checkpoints-level 3` | 0 of 30 | 0.13 to 0.28 s |
| qwen38 as shipped | 0 of 30 | 0.07 to 0.23 s |
| laguna as shipped | 0 of 30 | 0.09 to 0.14 s |
| qwen4 as shipped | 0 of 30 | 0.09 to 0.15 s |

- Neither a branch nor a client cut-off costs the prefix at this depth with short turns, on any preset.

**The length of the turn before the branch decides it, on inkling2 only.** The same probe with every turn forced to a
length (`branch:1536` generates exactly 1,536 tokens with `ignore_eos`, `branch-abort:320` cuts the stream after 320
events), six turns on 43K to 51K, thinking on. [Receipts](profiling/hol-probe-2026-12-16/output-length/).

| boot | turns | re-reads | first token, cached / re-read |
|---|---|---:|---:|
| inkling2 as shipped | branch after 256 tokens | 1 of 6 (turn 2) | 0.24 to 0.29 / 19.3 s |
| inkling2 as shipped | branch after 1,536 tokens | 3 of 6 (turns 2, 4, 6) | 0.24 to 0.28 / 19.4 s |
| inkling2 as shipped | branch after a cut at 320 events | 3 of 6 (turns 2, 4, 6) | 0.25 to 0.27 / 19.4 to 19.6 s |
| inkling2 as shipped | append after 1,536 tokens | 0 of 6 | 0.27 to 1.13 s |
| inkling2 as shipped | repeat after 1,536 tokens | 0 of 6 | 0.14 to 0.27 s |
| inkling2, `--hybrid-cache-checkpoints-level 3` | branch after 1,536 tokens | 0 of 6 | 0.24 to 0.28 s |
| laguna as shipped | branch after 256 / 768 / 1,536, append after 768 | 0 of 24 | 0.11 to 0.30 s |
| qwen38 as shipped | branch after 1,536 tokens | 0 of 6 | 0.18 to 0.19 s |

- A turn that hits the cached state and then generates a long answer loses that state for the next turn that
  branches before it: the server reports 0 cached tokens and reads the whole prefix again. A turn that re-read leaves
  the state in place, so the re-reads alternate.
- A conversation that only appends is not affected. That is the agent-scaffold shape: the client drops the
  reasoning and appends, and each turn's cached tokens end within 64 of the previous prompt. A repeated request is
  not affected either.
- On a sliding-window model level 3 changes one thing: it lifts the cap of one cached recurrent state per
  conversation path (`mamba_path_state_cap_of`); the window already makes level 2 checkpoint every prefill chunk.

**Level 3 at the preset's 4 request slots, boots in the order level 2, 3, 3, 2.**
[Receipts](profiling/hol-probe-2026-12-16/path-states/).

| | level 2 (boots 1 and 4) | level 3 (boots 2 and 3) |
|---|---:|---:|
| branch after 1,536 tokens at 51K, re-reads | 3 of 6 | 0 of 6 |
| branch after a cut at 320 events at 51K, re-reads | 3 of 6 | 0 of 6 |
| branch after 1,536 tokens at 188K, re-reads | 2 of 4 (97.9 s) | 0 of 4 (0.55 to 0.57 s) |
| append after 1,536 tokens at 51K, re-reads | 0 of 6 | 0 of 6 |
| one request at 27 / 8.8K / 62K / 211K input tokens, tok/s | 126.5 / 115.3 / 109.5 / 66.1 and 126.6 / 115.6 / 109.7 / 66.3 | 126.4 / 115.3 / 109.2 / 66.3 and 126.1 / 115.6 / 106.9 / 65.3 |
| 1,536-token outputs at 8.8K / 62K, tok/s | 223.1 / 200.4 and 223.6 / 200.8 | 223.1 / 200.7 and 220.1 / 200.4 |
| six concurrent sessions (344K tokens), summed session time | 1,544 s and 1,682 s | 1,585 s and 1,622 s |
| six concurrent sessions, correct of 90 | 79 and 76 | 82 and 83 |
| VRAM in use at the end, MiB per card | 28,651 and 28,645 | 28,651 and 28,653 |
| cached states of 257 slots on a fifth boot per level: after a 188K session / a 51K session / six sessions / six more | 3 / 10 / 34 / 34 | 50 / 54 / 65 / 69 |

- Greedy text hashes and verify counts are identical on all four boots at every depth, for 128-token and
  1,536-token outputs. Capabilities 4 of 5 on every boot (the checkpoint refuses video), 0 faults.
- The cap on states per path is the mechanism: `--mamba-max-states-per-path 2` re-reads like level 2 (1 of 6 after
  256 tokens, 3 of 6 after 1,536), a cap of 8 gives 0 of 12. qwen4, which ships level 3, gives 0 of 12.
- State slots are not the limit: 69 of 257 after twelve sessions that take the cache past the 517K token pool. The
  two six-session runs on that boot read 1,681 s and 1,683 s at level 2 against 1,631 s and 1,670 s, 82 and 69
  correct against 76 and 78. Wrong answers are another tool output's code or no answer inside 1,024 tokens, on both
  levels.
- Concurrency, three passes per boot of 1,024 tokens per request: 1 and 2 requests read the same (122.5 to 123.2 and
  160.1 to 161.0 tok/s on thinking rows, one level-2 pass at 153.5). At 4 requests the speed follows the text the
  batch wrote, which varies between passes on both levels while every prefill reports 0 cached tokens. The three
  texts that both levels wrote read 239.3 to 241.6 against 239.6 to 241.5, 231.5 against 231.1 and 206.1 against
  206.2 and 205.8 tok/s. Over all passes level 3 averaged 2 to 3 % lower at 4 requests through the texts that came
  up; one level-3 boot wrote thinking texts no level-2 boot wrote, at 221 to 234 tok/s.

**At the production flags level 3 has nothing to fix and costs session time.** 32 request slots, decode graphs to 32,
LoopCD, `--strip-thinking-cache`, `--swa-full-tokens-ratio 0.25`, memory fraction 0.82 (303,074 pool tokens, 214
state slots), boots in the order level 2, 3, 3, 2.
[Receipts](profiling/hol-probe-2026-12-16/path-states/production-flags/).

| | level 2 | level 3 |
|---|---:|---:|
| branch after 1,536 tokens at 51K, re-reads | 0 of 6 | 0 of 6 |
| 32 concurrent requests, thinking / answer rows, tok/s | 642 / 639 and 642 / 649 | 644 / 650 and 642 / 648 |
| twelve sessions (371K tokens against the 303K pool), summed session time | 5,526 s and 5,607 s | 5,840 s and 6,234 s |
| prompt tokens served from cache | 85.6 % and 83.2 % | 83.3 % and 79.6 % |
| turns after the first with nothing cached / partly cached | 12 / 1 and 15 / 0 | 2 / 14 and 6 / 16 |
| correct of 156 | 150 and 141 | 143 and 144 |
| cached states at the end, of 214 slots | 18 to 20 | 73 to 80 |
| free device memory at the end, MiB per card | 1,002 and 1,006 | 1,008 and 1,018 |

- Level 2 shows no re-read at these flags on any shape tried: a branch after 1,536 tokens or after a cut-off with
  thinking off, a branch after 256 tokens or after a cut-off with thinking on, 0 of 24 turns (level 3: 0 of 24).
  `--strip-thinking-cache` is the flag that does it: added alone to the preset's 4 slots at level 2 it reads 0 of
  18 where the preset read 3 of 6, thinking on and off
  ([receipts](profiling/hol-probe-2026-12-16/path-states/production-flags/thinking-off/)). It keeps only the
  prompt of a turn in the tree, so the long answer is never inserted behind the state.
- Under pool pressure level 3 trades turns with nothing cached for partly cached turns that still read most of the
  prompt (361K and 392K prompt tokens not cached on those turns). Summed session time is 8 % higher on average, 4 to
  13 % by pairing, with two boots a side.
- **Disposition.** `inkling2` takes `--hybrid-cache-checkpoints-level 3` at up to 4 request slots. Above 4 slots
  SGLang's level 2 stays, so the production command line is unchanged. `EXTRA_ARGS` with the flag sets either level
  at any slot count. Slot counts from 5 to 31 are not measured, and the stripped thinking cache was only probed
  for re-reads at the preset's flags, not gated as an alternative (issue #33).

## SWE-bench: the scorer failed the dataset's own patch on 26 of 300 instances; every v5 cell rescored (2026-12-16)

Issue #74, raised from the M4 rig for two psf/requests instances. Scoring the dataset's gold patch through
`score_docker.py` exactly as the cells are scored showed the problem was wider here: on 26 Lite instances no patch
could resolve, so every cell scored since early November had a ceiling of 274 and nothing in a report said so.
The check covered the 71 instances that no cell had resolved since 2026-11-01 (the other 229 have each been
resolved by at least one cell on this scorer). [Receipts](quality/swebench-gold-check-2026-12-16/);
method in [`FP8_BAKEOFF_SETUP.md`](../evals/swebench/FP8_BAKEOFF_SETUP.md), "Gold check".

| cause | instances | fix | gold after the fix |
|---|---:|---|---|
| local eval-image builds of 2026-09-18 whose unpinned dependencies drifted (matplotlib image comparisons, every sphinx test through docutils, pylint's checker registration, an html-parser change, `pkg_resources` in a pytest test) | 20: eight matplotlib, nine sphinx, `django-15789`, `pylint-6506`, `pytest-11148` | the Hub images (`hub-images.txt`, `REPLACE_LOCAL=1 pull_hub_images.sh`; the builds stay as `:local-build`) | 19 resolve every run; `matplotlib-23913` needs the next row too |
| a pass-to-pass test that times the host: `matplotlib-23913` expects a warning raised only when a legend placement takes over a second, and idle this host takes about one | 1 (also in the row above) | half a core for that instance's container (`score_docker.py` `CPU_LIMITS`, a CPU quota through the container shim) | 0 of 3 with no limit on an idle host, 3 of 3 at 0.5, 2 of 2 at 0.25 |
| the psf/requests suites call the public httpbin.org: a 2014 CA bundle that no longer verifies its certificate, 429 under eight workers, changed redirects | 5 of the 6 requests instances | a local httpbin behind the name httpbin.org with a per-host CA (`local_httpbin.py`, `eval_container_shim.py`) | 6 of 6, three runs out of three (1 of 6 against the public service) |
| `sympy-13177`: its tests end in a `RecursionError` on some runs, in the local build and in the Hub image | 1 | none | 2 of 5 runs; stays unreliable |

The 13 full cells were rescored on those 26 instances with each cell's own patches (`rescore_merge.py` keeps the
originals as `scores.pre-issue74.jsonl`, marks the rows, and refuses a changed patch or a lost resolve). 181
verdicts moved from unresolved to resolved and none the other way:

| cell | before | after | | cell | before | after |
|---|---:|---:|---|---|---:|---:|
| Qwen3.8 oh-my-pi | 174 | **189** (63.0 %) | | Qwopus oh-my-pi | 181 | **195** (65.0 %) |
| Qwen3.8 little-coder | 179 | **194** (64.7 %) | | Flint-FP8 DFlash2 oh-my-pi | 180 | **193** (64.3 %) |
| Qwen3.8 little-coder-rtk | 177 | **194** (64.7 %) | | Inkling-2-Mini oh-my-pi | 179 | **195** (65.0 %) |
| Qwen3.8 opencode | 175 | **189** (63.0 %) | | Qwen4 oh-my-pi, no draft | 153 | **168** (56.0 %) |
| Qwen3.8 opencode-dcp | 171 | **183** (61.0 %) | | Qwen4 oh-my-pi, MTP | 162 | **177** (59.0 %) |
| Qwen3.8 prime-agent | 168 | **179** (59.7 %) | | Qwen4 MTP, thinking off, 4 sessions | 166 | **179** (59.7 %) |
| Qwen3.8 deepagents-code | 125 | **136** (45.3 %) | | | | |

- **No comparison changes sign or significance.** McNemar exact, before and after
  ([pairs](quality/swebench-omp-pairs-2026-12-16.json), `pair_mcnemar.py`): Qwopus against Qwen3.8 p 0.36 and 0.46,
  Flint 0.47 and 0.68, Inkling 0.52 and 0.45, Qwen4 MTP against no draft 0.25 and 0.26, thinking off at 4 sessions
  against MTP 0.66 and 0.89. Every cell gained 11 to 17, so the ranking of models and of scaffolds stands; the six
  close scaffolds now span five points where they spanned four.
- 20 of the 26 instances are now resolved by at least one cell. Six are not, and for five of them that is the
  models, on images where the gold patch resolves: every applied patch fails a fail-to-pass test or, in three
  cells on `sphinx-7738`, passes it and breaks a pass-to-pass one (`pylint-6506`, `sphinx-7686`, `-7738`, `-8282`,
  `-8474`). The sixth is `sympy-13177`, where every cell's patch also fails the fail-to-pass test `test_mod`.
- The first pass skipped ten never-resolved instances because fewer than ten patches had applied to them; two of
  those (`sphinx-8474`, `pytest-11148`) were broken local builds. A gold check has to cover every instance no cell
  has resolved.
- The M4's other two harness faults do not occur here. No session or score log of a pytest instance carries the
  placeholder-version refusal (0 of 465 session logs, 0 of 317 score outputs): the rollouts run in the official
  image, which has the version installed. `pylint-6506` did fail here, but inside the locally built image rather
  than through pip's editable install, and its gold patch resolves on the Hub image.
- Earlier sections of this file and the dated receipts quote the counts as they were scored at the time. The
  hard-set cells of the Qwen4 tuning (68 instances) contain none of the 26 and are unchanged.

### The 47 subset cells of the LoopCD and pair work, rescored

Each holds one to five of the 26 instances, the same ones in every arm of a comparison. Rescoring each cell's own
patches for those instances (113 verdicts) moved 47 to resolved in 40 cells and none the other way
([summary](quality/swebench-gold-check-2026-12-16/5-subsets-rescore-summary.json),
[Inkling pairs](quality/swebench-gold-check-2026-12-16/5-loopcd-paired-vs-stock.json),
[Qwen4 pairs](quality/swebench-gold-check-2026-12-16/5-qwen4-36-pairs.json)). Gained / lost and the exact McNemar
p are against the comparison's reference cell.

| Comparison | As scored at the time | Rescored |
|---|---|---|
| Inkling 2 LoopCD, 96 paired instances: stock | 60 | 66 |
| the same: hidden 0.25 | 57 (3 / 6, p 0.51) | 64 (5 / 7, p 0.77) |
| the same: hidden 0.25, guided thinking | 60 (4 / 4, p 1.0) | 65 (5 / 6, p 1.0) |
| the same: logits 0.5, guided thinking | 57 (4 / 7, p 0.55) | 62 (5 / 9, p 0.42) |
| the same: logits 0.5 on 48 instances, stock 32 and 35 | 28 (1 / 5, p 0.22) | 31 (1 / 5, p 0.22) |
| Qwen3.8 looped decode, 36 paired instances: stock / T=2 / T=3 with LoopCD | 23 / 21 / 21 (p 0.69, 0.63) | 24 / 22 / 22 (p 0.69, 0.63) |
| Qwen4, 36 instances: MTP draft against no draft | 24 against 15 (9 / 0, p 0.004) | 25 against 16 (9 / 0, p 0.004) |
| Qwen4: thinking off with the draft against no draft | 20 against 15 (5 / 0, p 0.06) | 21 against 16 (5 / 0, p 0.06) |
| Qwen4: thinking against thinking off, both with the draft | 24 against 20 (4 / 0, p 0.13) | 25 against 21 (4 / 0, p 0.13) |
| Qwen4: 2 passes against stock | 15 against 15 (4 / 4) | 15 against 16 (4 / 5) |
| Qwen4: SGLang's cache split against 32 state slots | 18 against 21 (0 / 3, p 0.25) | 19 against 22 (0 / 3, p 0.25) |

No comparison made in this file changes sign or crosses p 0.05. Among all 66 pairs of the twelve 36-instance Qwen4
cells no pair changes sign; one pair that no section compares (2 passes without the draft against a cache cell
with it) moves from p 0.07 to 0.04. The README's LoopCD sentence now reads 62 against 66.

**The repaired scorer on all 300 (2026-12-18).** The dataset's own patch resolves 297 of 300
([summary](quality/swebench-gold-check-2026-12-16/6-gold-all-summary.json), each failure scored twice more:
[repeats](quality/swebench-gold-check-2026-12-16/6-gold-all-repeats-summary.json)). The three fail in all three runs:

- `sphinx-doc__sphinx-8721`: its eval image is a local build of 2026-09-18 with docutils 0.23. That release has no
  `docutils.utils.roman`, and the image has no `roman` package, so no Sphinx test app can load the LaTeX builder.
  Of 20 cells, the one that resolved it had patched `sphinx/writers/latex.py`.
- `sympy__sympy-13146`: also a local build of that date; `test_evalf_bugs` dies in a recursion through the
  assumptions system. 2 of 24 cells resolved it.
- `sympy__sympy-13177`: already on the Hub image; `test_powers_Rational` or `test_mod_inverse` fails intermittently
  (gold 2 of 5 on Dec 16, 0 of 3 now). No cell has resolved it.

The other 241 instances still on local builds of that date resolve. Job 6510 put the first two on the Hub images and
scored gold three times ([driver log](quality/swebench-gold-check-2026-12-16/7-hub-two.driver.log)):

- `sphinx-8721` resolves 3 of 3 on the Hub image: the local build was broken. It stays on the Hub image, and job 6521
  rescores the 15 cells that hold a patch for it (none of the subset cells does).
- `sympy-13146` resolved 2 of 3 on the Hub image, so it was 0 of 3 on the local build by chance. Five more runs on
  each image, each with `PYTHONHASHSEED` fixed to a seed of an earlier pass or failure, give the local build 4 of 5
  and the Hub image 3 of 5. The same seed passes on one run and fails on the next, so sympy's random hash seed does
  not decide it ([seed check](quality/swebench-gold-check-2026-12-16/8-seed-check.log)). Gold resolves 4 of 8 on the
  local build and 5 of 8 on the Hub image. It goes back to the local build, which the cells were scored on, and is
  not rescored.
- `sympy-13177` resolved 2 of 3 more (4 of 11 in all).

Two instances, `sympy-13146` and `sympy-13177`, are unreliable in either image: a patch that fixes either can still
be scored unresolved, and a cell's count can move by one on each between scorings.

**`sphinx-8721` rescored (job 6521, [summary](quality/swebench-gold-check-2026-12-16/9-sphinx-rescore-summary.json)).**
Every one of the 15 cells' patches for it resolves on the Hub image: 14 cells gain one resolve, and little-coder-rtk
keeps the one it had (its patch also resolves on a working image). Folded in with `rescore_merge.py --tag issue74s`.
Full cells: Qwopus 196, Inkling 196, Flint 194, Qwen3.8 oh-my-pi 190 (opencode 190, little-coder 195,
little-coder-rtk 194, opencode-dcp 184, prime 180, dcode 137), Qwen4 MTP 178, no draft 169, MTP thinking off at 4
sessions 180; the #76 rest cells 157 and 154 of 232. Every cell gained the same instance, so no paired comparison
moves (McNemar p as before). With gold at 297 of 300 plus two flaky instances, the scorer's ceiling is 298 to 300.

## Qwen3.6 request slots, and `qwen36-27b` FP8 could not hold its own context: memory fraction 0.85 (2026-12-16)

Issue #30, the pool record for the DeltaNet presets other than `qwen38`. FP8 builds, the checkpoints on this host;
state slots at five per request slot plus two; sizes are per card. "As shipped" declares 8 request slots on 8 state
slots, which the server caps to one running request. Eight boots, 0 GPU faults, capabilities 5/5 on each.
[Receipts](profiling/qwen36-request-slots-2026-12-16/).

| preset | `--max-running` | state slots | state cache | KV pool | token pool | one request, tok/s at 24 / 7.3K / 52K |
|---|---|---:|---:|---:|---:|---:|
| `qwen36-27b` | as shipped | 8 | 1.27 GB | 2.70 GB | 176,940 | 16.9 / 16.8 / 16.2 |
| | 1 | 7 | 1.12 GB | 2.84 GB | 186,336 | 17.0 / 16.9 / 16.5 |
| | 2 | 12 | 1.83 GB | 2.12 GB | 139,356 | 17.0 / 16.9 / 16.5 |
| | 4 | 22 | 3.23 GB | 0.70 GB | 45,396 | 17.0 / 16.9 / not served |
| `qwen36-moe` | as shipped | 8 | 0.53 GB | 7.34 GB | 1,538,527 | 40.0 / 39.6 / 38.5 |
| | 1 | 7 | 0.47 GB | 7.40 GB | 1,551,103 | 40.0 / 39.5 / 38.6 |
| | 2 | 12 | 0.76 GB | 7.10 GB | 1,488,223 | 40.0 / 39.5 / 38.6 |
| | 4 | 22 | 1.35 GB | 6.50 GB | 1,362,463 | 40.0 / 39.6 / 38.7 |

- A request slot costs about 47K tokens of pool on `qwen36-27b` and about 63K on `qwen36-moe`. The single-user decode
  cost is nil on both: rates agree within 2 % and the greedy text is identical on every boot of a preset.
- `qwen36-moe` keeps 1.36M tokens at four slots, more than five contexts. Whether its preset takes more than one
  running request is issue #69's session replay.
- **`qwen36-27b` on the FP8 build declared 262,144 tokens of context over a 176,940-token pool.** A 197,326-token
  prompt was refused ("Input length (197326 tokens) exceeds the maximum allowed length (176933 tokens)"). The preset
  ran at a memory fraction of 0.80 with 6.5 GB per card left after the pools.

At `--mem-fraction 0.85` the pool is 279,787 tokens with 4.9 GB per card left after the pools
([receipts](profiling/qwen36-request-slots-2026-12-16/mem-fraction/), three boots):

| check at 0.85 | result |
|---|---|
| capabilities | 5/5 on each boot, including after the deepest requests of a boot |
| cold prefill at 7,331 / 58,483 / 197,326 input tokens | 1,550 / 1,458 / 957 tok/s (4.7 / 40.1 / 206.2 s) |
| decode at 24 / 7,331 / 51,761 / 175,753 / 254,251 input tokens | 17.0 / 16.0 / 16.5 / 15.7 / 15.2 tok/s (medians) |
| natural needle, flushed | 3 of 3 depths at 209,767 tokens, 2 of 2 at 258,311 (340 s and 327 s per request) |
| VRAM high-water mark | 29,770 and 29,537 MiB of 32,624 per card, after the decode at 254K |
| GPU faults, tracebacks, out-of-memory lines | 0, 0, 0 |

- **The FP8 build of `qwen36-27b` now boots at 0.85** (`--mem-fraction` still overrides). The 0.87 arm was not
  needed. An AWQ checkpoint keeps 0.80: none is on this host, so nothing was measured for it.
- Decode at 24 and 52K input tokens matches the 0.80 boots (16.9 and 16.2 there). The 7.3K point had two slow runs
  of three at 0.85 (16.9, 16.0, 13.0 against 16.8, 16.8, 16.7 at 0.80); every other depth repeated within 0.1 tok/s.
- A second request slot would take the pool back under the context (279,787 less about 47K), so the preset stays at
  one running request.
- The first full-depth job asked the needle probe for `--lengths 242000` on an extrapolated ratio; the tokenizer
  counts that prompt as 264,042 tokens and the server refused it. The probe's length is not linear in tokens.
  `mem-fraction/needle_tok.py` counts a probe prompt with the model's tokenizer on the CPU, and its count matched the
  server's on both lengths.

## Context-overflow 400: the tokenizer manager's wording ended oh-my-pi sessions where it should compact; patch 171 (2026-12-16)

Issue #75, found on the M4 rig. oh-my-pi decides from the text of a 400 whether the context overflowed: on a match it
compacts its history and sends the turn again, otherwise the session ends. The list in the pinned 18.12.2 binary
has 26 patterns. SGLang v1.0.0 raises three context-limit messages.
[Receipts](validation/context-overflow-wording-2026-12-16/).

| check | message | read as an overflow |
|---|---|---|
| tokenizer manager, prompt over the context | "The input (N tokens) is longer than the model's context length (M tokens)." | **no** |
| tokenizer manager, prompt plus `max_tokens` over the context | "Requested token count exceeds the model's maximum context length of M tokens. ..." | yes |
| scheduler, prompt over the token pool (`validate_input_length`) | "Input length (N tokens) exceeds the maximum allowed length (M tokens). This model's maximum context length is M tokens on this server. ..." | yes |

- **Patch 171** appends OpenAI's sentence to the first message, the same hunk as the M4 rig's patch 087. On `laguna`
  as shipped a 330,051-token prompt now gets "The input (330051 tokens) is longer than the model's context length
  (262144 tokens). This model's maximum context length is 262144 tokens on this server. Use a shorter input.", which
  matches; a short request on the same boot answers 200.
- On this rig no archived session ended on the old wording: 0 hits in 98 run directories and in the oh-my-pi session
  store. The lanes serve 262,144 tokens and the client's own compaction threshold fires first. The fix matters for
  the small-context presets and keeps the three rigs on one wording.
- `scripts/test/test_context_overflow_wording.py` renders every length-check message from the server source and
  requires one of the client's patterns to match; it fails on the unpatched tree. The patch went into the serving
  tree in a queue slot of its own (apply, compile, unit test, rollback on a failure). Replay gate: 133 patches,
  0 apply failures, 214 paths, 0 mismatches.

## fp8 QK dot on laguna: cold prefill 2.3 times faster at 198K, three needle cells lost from 134K; the preset keeps the bf16 upcast (2026-12-16)

Issue #25. Patch 108's fp8 QK dot in extend attention is on for the presets that passed its gate (an equal needle
grid and reasoning probe on both arms). `laguna` (FP8 KV cache, short cache hits already on the split-KV route) had
no gate run. Gate: four boots in the order upcast, fp8, fp8, upcast. One needle cell missed under the fp8 dot, so a
control grid followed on four more boots in the order fp8, upcast, upcast, fp8 (natural haystack, greedy, cache
flushed before every cell). 0 GPU faults in eight boots.
[Receipts](profiling/extend-fp8qk-laguna-2026-12-16/); gate needle JSON in `quality/laguna-qk{0,1}-fp8qk.json`.

| | bf16-upcast QK (preset as shipped) | fp8 QK (`SGLANG_EXTEND_FP8_QK=1`) |
|---|---:|---:|
| cold prefill at 7.4K / 58.8K / 198K input tokens, s | 0.81, 0.80 / 15.40, 15.39 / 141.8, 142.1 | 0.76, 0.76 / 9.05, 9.04 / 61.9, 61.8 |
| cache-hit turn of 1 or 64 new tokens at 52K / 103K, s | 0.10 to 0.12 / 0.16 to 0.17 | 0.10 to 0.11 / 0.16 |
| decode at 62 / 7.4K / 52K, tok/s | 70.5, 70.7 / 68.7, 68.9 / 64.5, 64.9 | 71.0, 70.9 / 69.1, 69.0 / 64.9, 64.8 |
| reasoning probe at 33K / 131K | 100 % / 100 % | 100 % / 100 % |
| capabilities | 3/5 (text-only model: vision and video fail on both arms) | 3/5 |

Needle cells (found on both boots of an arm, or missed on both; seconds are the whole request):

| input tokens | depth 0.1 / 0.5 / 0.9, bf16-upcast QK | depth 0.1 / 0.5 / 0.9, fp8 QK | request s, upcast vs fp8 |
|---:|---|---|---:|
| 33,273 (gate) | found / found / found | found / found / found | 6.4 vs 4.4 |
| 100,275 | found / found / found | found / found / found | 40 vs 20.5 |
| 134,075 (gate and control) | found / found / found | **miss** / found / found | 68.5 vs 32.5 |
| 168,977 | found / miss / found | found / miss / **miss** | 105.5 vs 47.7 |
| 203,480 | miss / miss / found | miss / miss / **miss** | 150 vs 71 (a 316-token answer) |
| control grid total | 9 of 12 | 6 of 12 | |

- Each arm repeats cell by cell on its second boot (the same found flags, output lengths and answer tails), so the
  differences are between the arms, not between boots. The 134K cell at depth 0.1 missed in the gate and in both
  control boots.
- The fp8 dot loses three cells the upcast finds and gains none. Its misses answer a problem from the haystack
  ("The secret password is: 1/6") or run to the 2,048-token cap.
- The preset as shipped finds 6 of 6 at 100K and 134K and 3 of 6 at 169K and 203K: on this distracting haystack
  Laguna's retrieval already thins above 134K with the upcast, and the fp8 dot moves that edge down.
- The speed gain is cold prefill only (1.07 times at 7.4K, 1.7 times at 58.8K, 2.3 times at 198K). Cache-hit turns
  take the split-KV route on this preset and decode does not change. Boot a of each arm paid first-use compiles in
  its first cache-hit rows (the fp8 boot a median for 1 new token at 52K reads 0.33 s for that reason and is left
  out of the range above).
- **Disposition.** `laguna` keeps the bf16 upcast: the gate the other presets passed is an equal needle grid, and
  here the fp8 dot costs retrieval from 134K. `SGLANG_EXTEND_FP8_QK=1 ./scripts/launch.sh laguna` runs it for a
  workload bound by cold prefill below about 100K, where both grids are equal.

## All-reduce inputs above the staging buffer: upstream's piecewise loop and RCCL are equal on qwen38 (2026-12-15)

Issue #42. On a PCIe-linked pair patch 129 keeps all-reduce inputs larger than the 16 MiB staging buffer on RCCL;
upstream reduces them in buffer-sized pieces through the custom all-reduce. Every 4,096-token prefill chunk is
oversized, so cold prefill is where the two could differ. One dev tree with a switch between the two paths, preset
`qwen38` as shipped, four boots in the order RCCL, pieces, pieces, RCCL.
[Receipts](profiling/allreduce-oversize-ab-2026-12-15/).

| | RCCL (patch 129 as carried) | pieces of 16 MiB (upstream's loop) |
|---|---:|---:|
| cold prefill at 7.3K / 58.5K / 197K input tokens, s | 2.75, 2.74 / 22.94, 22.99 / 98.35, 98.51 | 2.73, 2.74 / 22.89, 22.92 / 98.24, 98.36 |
| decode at 24 / 7.3K / 52K / 176K, tok/s | 57.7 / 66.3 / 60.8 / 52.2 | 57.8 / 66.3 / 60.8 / 52.2 |
| needle at 138K, depths 0.1 / 0.5 / 0.9 | 3 of 3 | 3 of 3, the same output lengths |
| capabilities | 5/5 | 5/5 |

- The two paths are within 0.2 % at every point, and the greedy text is identical on every boot at all four
  depths (the sum of two ranks is the same either way). 0 GPU faults, no rank-data overflow.
- **Disposition.** Null: the cap in patch 129 stays as carried, because switching would edit the serving tree for
  no gain. If the cap conflicts in a later rebase it can give way to upstream's loop without another speed gate.
  The switch itself is not carried (its diff is in the receipts).

## gemma4-12b: needle retrieval holds through 84K input tokens and is unreliable from 100K; the checkpoint, not the 4-bit weights or the FP8 KV cache (2026-12-15)

Issue #73. The needle grid run for the CUDA-graph change missed every cell at 136K and 257K input tokens on
`gemma4-12b`, with graphs and without. Natural haystack (`quality/haystack-platypus.txt`, worked Q&A problems),
greedy, cold cache per cell, one sentence carrying a password and a question at the end.
[Receipts](quality/gemma4-12b-needle-2026-12-15/); the first two grids are in
[`profiling/cuda-graph-remaining-presets-2026-12-15/`](profiling/cuda-graph-remaining-presets-2026-12-15/).

| input tokens | depths | preset as shipped (AWQ weights, FP8 KV) |
|---:|---|---|
| 8.6K, 33.8K, 50.6K, 67.4K, 84.4K | 0.1, 0.5, 0.9 | found, 15 of 15 |
| 101.7K | 0.5 | found |
| 122.6K, 129.1K, 133.1K | 0.5 | miss, 3 of 3 |
| 136.1K | 0.1, 0.5, 0.9 | miss, 3 of 3 |
| 257.2K | 0.5 | miss |

| input tokens, depth 0.5 | preset | AWQ weights, BF16 KV | BF16 checkpoint, FP8 KV |
|---:|---|---|---|
| 101,743 | found | miss | miss |
| 122,597 | miss | miss | found |
| 129,135 | miss | miss | miss |
| 133,130 | miss | miss | miss |

- Every miss answers one of the worked problems inside the haystack instead of the question at the end
  (for example "The secret password is 1000."). The same needle in 131K tokens of plain filler is found, and the
  model's position limit is 262,144, so the miss is distraction at depth, not a context limit.
- Neither control restores retrieval. The unquantized BF16 checkpoint misses three of four cells and a BF16 KV
  cache misses all four, so an FP8 build of this model or a KV change would not fix it. Each arm finds a
  different single cell from 100K on, which is a model at its limit on this haystack.
- Graphs and eager give the same cells and the same text (10 of 10 cells compared).
- `gemma4-31b` found 9 of 9 through 103K on the same haystack
  ([receipt](quality/gemma4-31b-graph-needle.json)).
- **Disposition.** No change to the preset. The README row states the measured retrieval depth next to the 256K
  context: retrieval holds through 84K input tokens at three depths. Work that needs a fact recalled from deeper
  in a distracting context belongs on another preset.

## Qwen3.8 at 2 to 4 request slots: state slots follow `--max-running`; three slots take 18 to 19 % less session time on replayed agent sessions (2026-12-15)

Issue #69. The `qwen38` preset pins 8 recurrent-state slots and the server needs five per running request, so it
ran one request at a time whatever `--max-running` said. Seven boots of the DSpark default in the order 1, 3, 3c,
2, 4, 3c, 3 request slots, with five state slots per request slot plus two and decode graphs to the slot count
(3c adds level-3 checkpoints and cost-based state eviction). Every boot ran the capability probes and `decode_ab`
(thinking off, `ignore_eos`, 3 runs of 128 tokens). The 1, 3 and 3c boots replayed six recorded agent sessions,
three at a time, from an empty cache: 510 turns, 32.8M prompt tokens, token counts and waits as recorded.
[Receipts](qwen38-27b-fp8/request-slots-2026-12-15/).

| request slots | state slots | token pool | one request, tok/s at 24 / 7.3K / 52K input tokens | capabilities |
|---|---:|---:|---:|---|
| 1 (as shipped) | 8 | 428,579 | 57.8 / 66.1 / 59.5 | 5/5 |
| 2 | 12 | 382,047 | 57.8 / 66.1 / 59.5 | 5/5 |
| 3 | 17 | 331,935 | 58.3 / 66.7 / 60.0 | 5/5 |
| 4 | 22 | 281,823 | 58.4 / 66.8 / 60.0 | 5/5 |

| replay arm | summed session s | summed request s | first-token wait, median / p90 s | turns waiting 4 s or more | whole-prompt re-reads |
|---|---:|---:|---:|---:|---:|
| 1 slot | 2,283 | 1,408 | 1.73 / 3.80 | 37 (195 s) | 0 |
| 3 slots, boot 1 | 1,867 | 992 | 0.36 / 0.83 | 4 (22 s) | 0 |
| 3 slots, boot 2 | 1,853 | 978 | 0.35 / 0.75 | 3 (17 s) | 0 |
| 3 slots, level 3, cost-based eviction, boot 1 | 2,094 | 1,219 | 0.36 / 0.79 | 7 (110 s) | 3 (158K tokens) |
| 3 slots, level 3, cost-based eviction, boot 2 | 1,944 | 1,069 | 0.37 / 0.81 | 5 (31 s) | 0 |

- Each request slot costs about 50K tokens of pool. Four slots is the most that keeps the pool above the
  262,144-token context.
- One request decodes the same at every slot count, and the greedy text is identical over all seven boots at
  24, 7.3K and 52K input tokens. At 176K every boot produces the same two continuations (48.7 and 53.8 tok/s),
  so the median of three flips between them and does not rank the arms.
- Three slots take 18 to 19 % less summed session time than one. The gain is waiting: with one slot the three
  sessions queue behind each other (37 turns waited 4 s or more for a first token against 3 and 4).
- Level-3 checkpoints with cost-based eviction were slower than the slot split alone in both boots (5 and 12 %),
  and one boot re-read three whole prompts of 48K to 58K tokens. The live prompts summed to 57 to 68 % of the
  pool at those turns, so the token pool was not full; 17 state slots leave five for saved states while three
  requests run. On Qwen4 the same two flags won with 32 state slots and the pool overflowing.
- The replay never passed 75 % of the pool on any arm, so it does not measure what the smaller pool costs once
  sessions outgrow it. 0 GPU faults, 0 errors and 0 token mismatches on all boots.
- **Disposition.** `launch.sh qwen38 --max-running N` for N from 2 to 4 now sets 5N + 2 state slots and decode
  graphs to N. The default stays at one request slot: the single-user pool is 29 % larger there, and the
  repository's first target is one user at long context. Level-3 checkpoints and cost-based eviction are not set
  on `qwen38`.

## CUDA graphs on the last three eager presets: +96 % on gemma4-12b, +36 % on qwen3vl-32b FP8, +9 % on qwen36-27b FP8 at one request (2026-12-15)

Issue #53. Per preset three boots in the order graph, eager, graph, each with the capability probes, `decode_ab`
(thinking off, `ignore_eos`, 3 runs of 128 tokens) and one 2,000-token greedy generation. Then a natural-haystack
needle grid under graphs (greedy, cold cache per cell) with an eager control, and concurrency passes.
`qwen36-27b` and `qwen3vl-32b` ran their FP8 builds; the AWQ builds are no longer on this host.
[Receipts](profiling/cuda-graph-remaining-presets-2026-12-15/).

| preset | input tokens | eager tok/s | graphs tok/s | 2 / 4 / 8 requests, eager | graphs | needle under graphs |
|---|---|---:|---:|---:|---:|---|
| `gemma4-12b` AWQ | 26 / 7.4K / 29K | 33.5 / 33.2 / 33.0 | 65.5 / 62.5 / 61.2 | 40 / 80 / 157 | 42 / 84 / 164 | 6 of 10, the eager boot misses the same 4 cells with the same text (issue #73) |
| `qwen3vl-32b` FP8 | 20 / 7.3K / 21K | 15.2 / 15.3 / 15.2 | 20.6 / 19.9 / 19.3 | 30 / 60 / 119 | 40 / 78 / 147 | 6 of 6 through 25K |
| `qwen36-27b` FP8 | 24 / 7.3K / 29K / 176K | 15.6 / 15.5 / 15.5 / 14.8 | 17.0 / 16.8 / 16.7 / 15.6 | serves one request | | 9 of 9 through 170K |

- Greedy text is identical to eager at every depth and over the 2,000-token generation on all three presets.
  Capabilities are equal between the arms (the `qwen3vl-32b` thinking probe fails on both: the preset has no
  reasoning parser by design). 0 GPU faults.
- At 257K input tokens `gemma4-12b` decodes at 50.9 tok/s under graphs against 33.3 eager (the server's
  throughput line during the deepest needle cell).
- The graphs take 0.98 GB per card on `gemma4-12b` (batch sizes 1, 2, 4, 8), 0.33 GB on `qwen3vl-32b` and
  0.34 GB on `qwen36-27b`. The token pools are unchanged.
- A first-use kernel compile is not a graph cost. The first 4-request pass on `gemma4-12b` under graphs read
  24 tok/s because a Triton attention kernel took 24 s to compile during it, and the eager boot ran second with
  the kernel on disk. Three more boots (graph, eager, graph, three passes each) had no serving-time compile and
  give the concurrency columns above.
- On `gemma4-12b` two overlapping requests are slower than the same two in turn on both arms (42 tok/s total
  against 65 for one request): the AWQ path has no fast kernel above one row.
- **Disposition.** Graphs are the default on `gemma4-12b` and on the FP8 builds of `qwen36-27b` and
  `qwen3vl-32b`; `DISABLE_CUDA_GRAPH=1` turns them off. The AWQ builds of the last two were not measured and
  stay eager. No current preset launches eager any more.

## Flint: decode graphs up to 8 requests cost 44 MiB and about 1 % at one request, and give 2.5 to 3.1 times at 2 to 8 (2026-12-15)

Issue #43. The `flint` preset captured a decode graph for one request only, so any second request moved the whole
batch out of the graph. Four boots in the order 1, 8, 8, 1 (`--cuda-graph-max-bs-decode`), each with the pool size,
VRAM in use, capabilities, `decode_ab` at four depths (thinking off, `ignore_eos`, 3 runs) and one
`concurrent_decode` pass. [Receipts](profiling/flint-decode-graphs-8-2026-12-15/).

| | graph for 1 request | graphs to 8 |
|---|---:|---:|
| pool, tokens | 1,044,688 | 1,044,688 |
| VRAM in use at boot, MiB per card | 28,703 | 28,747 |
| one request at 14 / 7.3K / 52K / 176K input tokens, tok/s | 46.1 / 45.4 / 44.1 / 40.4 | 45.6 / 44.8 / 43.5 / 40.2 |
| 2 / 4 / 8 requests, total tok/s | 27 / 55 / 108 | 85 / 148 / 268 |

- Two overlapping requests on the one-request graph decode at 13 tok/s each, slower than running them in turn.
- One request reads 0.5 to 1.3 % lower with graphs to 8. One of the two boots carries that (2 % low at short
  depth, the other within 0.3 %); two boots per arm do not separate it from boot variance.
- Greedy text is identical across all four boots at every depth, and capabilities are equal (text-only model).
- **Disposition.** The preset now captures graphs up to its slot count, 8 at most. An `EXTRA_ARGS`
  `--cuda-graph-max-bs-decode N` still wins. The fan-out eval already ran this configuration: 11 of 24 modules
  against 1.

## Hardware compute queues: 8 against 4 on five presets shows no slow decode state and no speed difference (2026-12-15)

Issue #62. On Qwen4, `GPU_MAX_HW_QUEUES=8` (the fleet default in `scripts/common.sh`) puts each captured decode graph
at random in a state about 20 ms a step slower, so the `qwen4` preset exports 4. The same test on the other serving
presets: boots in the order 8, 4, 4, 8 (`qwen38` serves one request and got eight boots), three passes of
`concurrent_decode` over 1 to 8 requests on each boot, decode graphs captured to 8. A cell is one boot, pass and
request count; it is slow under 0.85 of the best rate any boot reached at that count.
[Receipts](profiling/fleet-hw-queues-ab-2026-12-15/).

| preset | cells per arm | slow at 8 | slow at 4 | median tok/s at 1 / 4 / 8 requests, 8 queues | 4 queues |
|---|---:|---:|---:|---:|---:|
| `inkling2` | 36 | 0 | 0 | 103.0 / 205.0 / 330.4 | 104.5 / 207.4 / 334.4 |
| `flint` | 36 | 1 | 0 | 45.7 / 157.4 / 267.9 | 45.7 / 157.4 / 268.8 |
| `laguna` | 36 | 1 | 0 | 70.4 / 225.9 / 383.8 | 70.3 / 226.4 / 384.1 |
| `nemotron-omni` | 36 | 1 | 0 | 89.5 / 262.8 / 428.0 | 89.5 / 261.9 / 428.0 |
| `qwen38` | 12 | 0 | 0 | 72.2 | 72.2 |

- No preset shows Qwen4's state. Each of the three slow cells is the first pass at one request count on the
  preset's first boot of the job, and the next two passes on the same boot read normal; on Qwen4 the state stays
  with the graph. On `flint` and `laguna` the server log shows a Triton kernel compiled during that pass (1.2 to
  1.5 s). The first boot of every preset was an 8-queue boot, so these cells say nothing about the queue count.
- Speed is equal between the arms on four presets (within 0.3 %). `inkling2` reads 1.2 to 2.8 % higher at 4 because
  one of its two 8-queue boots sat 2.5 % low at every request count; two boots per arm do not settle that.
- 0 GPU faults and 0 tracebacks in 24 boots.
- **Disposition.** The fleet default stays at 8 and `qwen4` keeps 4. Not run: 3 queues (issue #65 counts one
  runtime queue on top of the configured number).

### The production Inkling 2 command line: equal at 8 and 4 queues (2026-12-16)

32 request slots, decode graphs to 32, LoopCD, stripped thinking cache, sliding-window pool ratio 0.25, memory
fraction 0.82. Eight boots in the order 8 4 4 8 4 8 8 4, three passes of `concurrent_decode` at 1, 8, 16 and 32
requests ([receipts](profiling/inkling2-prod-hw-queues-2026-12-16/)).

| | 8 queues | 4 queues |
|---|---:|---:|
| slow cells (under 0.85 of the best rate at that count) | 0 of 48 | 0 of 48 |
| median tok/s at 1 / 8 / 16 / 32 requests | 84.4 / 282.0 / 451.9 / 659.5 | 84.5 / 283.4 / 452.9 / 658.4 |
| one request across the four boots | 84.2 to 84.8 | 84.3 to 84.8 |

- The table is the job's second run, on a quiet host. The first run overlapped launcher dry runs, git and GitHub
  posts on the host CPU during boots 1 to 4: those boots read 82.1 to 83.3 tok/s at one request on both arms against
  84.3 to 84.8 on boots 6 to 8, and the run's one slow cell (8 queues, boot 4, third pass, 8 requests: 225.9 tok/s,
  36 ms a step against 29) fell in that window. Both runs are in the receipts. A throughput A/B on this host needs
  an idle CPU: 2 % is larger than most differences this file reports.
- 0 GPU faults in 16 boots. The 2.5 % low boot of the fleet job did not repeat.

### Custom all-reduce on Qwen4 at 4 queues: no slow boot, verify cycle 0.4 to 0.5 % shorter, not adopted (2026-12-16)

The one-stage custom all-reduce was rejected on `qwen4` because 5 of 11 boots decoded at about 37 ms a step. That
was at 8 queues. Eight boots of the preset (4 queues, MTP at 2 steps) in the order c r r c c r r c
([receipts](profiling/qwen4-custom-ar-4-queues-2026-12-16/)):

| | custom all-reduce | RCCL |
|---|---:|---:|
| boots in the slow state | 0 of 4 | 0 of 4 |
| fast-check step, median per boot, ms | 24.69 to 24.75 | 24.78 to 24.81 |
| verify cycle at 35 / 7.3K / 52K input tokens, median of 12 runs, ms | 24.50 / 24.83 / 24.96 | 24.62 / 24.93 / 25.08 |
| median tok/s at 1 / 2 / 4 / 8 requests, 8 cells each | 88.9 / 153.1 / 257.1 / 377.6 | 91.0 / 150.2 / 258.6 / 377.4 |

- The slow boots belonged to the queue count, not to the all-reduce. Four boots per arm do not exclude a rare
  slow boot.
- The cycle is 0.10 to 0.12 ms shorter on every run (the ranges of the two arms do not overlap at any depth).
  Single-request tok/s with the draft follows the text, which differs on every run of both arms (accepted tokens
  per cycle 1.94 to 2.21), and concurrent throughput is equal within the spread between passes.
- **Disposition.** Not adopted: 0.4 to 0.5 % does not pay for a second all-reduce path in the preset. `qwen4` stays
  on RCCL; `ENABLE_CUSTOM_ALL_REDUCE=1` still opts in.

## SWE-bench patch capture: a binary-file stub made the Docker scorer reverse the source change and report the patch applied (2026-12-15)

The Docker lane captured `git add -A && git diff --cached`, which writes a generated binary file as a
`Binary files ... differ` stub. On such a row the scorer's strict `git apply` fails, `git apply --reject` applies the
text hunks and exits non-zero, and the last fallback `patch --fuzz=5` finds them applied and reverses them. The row
is tested without its source change and reads "applied, unresolved".

| Archive audit ([`audit_patch_capture.py`](../evals/swebench/audit_patch_capture.py), [receipt](../evals/swebench/patch-capture-audit-2026-12-15.json)) | Count |
|---|---|
| Runs, prediction rows, scorer logs | 98, 7,265, 5,882 |
| Rows with a binary stub | 7 |
| Docker-scored among them, strict apply failed | 6 of 6 (and in no other row) |
| Source hunk reversed | 5 (`django__django-12113` in four lanes, `sphinx-doc__sphinx-8506` in one) |
| oh-my-pi sessions (3,380) that committed their work | 1, which reset the commit; nothing lost |
| Sessions killed at the wall with their edit in a stash, empty patch | 2 |

The five reversed rows scored again with the stub dropped
([receipt](../evals/swebench/patch-capture-rescore-2026-12-15.json)): strict apply succeeds, nothing is reversed, and
all five stay unresolved. No published cell changes; the Inkling omp cell stays 179 of 300.

Disposition: the capture diffs against the session's start commit (committed work stays in the patch), binary and
non-UTF-8 sections are dropped at ingestion and again in the scorer for older lanes, and a stash left at exit is saved
as a receipt and never applied (`test_patch_capture.py`). Whether a stash at the wall should count stays open.

## Qwen4-35B-A3B at the wall: long thoughts with thinking on, tool-call cycles with thinking off (2026-12-15)

The M4 rig's counter ([`session_stats.py`](../evals/swebench/session_stats.py), unchanged from that repo: the longest
stretch in which every turn's tool calls equal those one to four turns earlier, and oh-my-pi's own loop interrupts)
over the sessions of five lanes, joined to each lane's verdicts by
[`cycle_stats.py`](../evals/swebench/cycle_stats.py)
([receipt](../evals/swebench/cycle-stats-qwen4-2026-12-15.json)):

| Lane | Sessions | Killed at the wall | Sessions with a cycle of 10+ turns (at the wall) | Turns inside those cycles | omp loop interrupts | Median reasoning share of output tokens |
|---|---|---|---|---|---|---|
| thinking, no draft, 6 sessions (153) | 300 | 118 | 0 | 0 of 10,938 | 0 | 83 % |
| thinking, MTP, 6 sessions (162) | 300 | 77 | 0 | 0 of 11,595 | 0 | 84 % |
| thinking, MTP, hard set, 4 sessions | 68 | 29 | 0 | 0 of 3,241 | 0 | 87 % |
| the same with a thinking budget of 8,192 | 68 | 26 | 0 | 0 of 3,464 | 0 | 87 % |
| thinking off, MTP, 4 sessions (166) | 300 | 48 | 19 (18) | 4,023 of 41,589 | 351 in 24 sessions | 0 % |

With thinking on no session repeats itself: the longest cycle in 736 sessions is 4 turns and omp's guard never fires.
A wall ending there is thought (the sections below). With thinking off 18 of the 48 wall endings are inside a cycle,
13 of them alternating two calls, which omp's guard (five identical calls in a row) does not count; the cycles are
41 % of those 18 sessions' request time. 5 of the 18 resolve anyway, 10 leave a wrong patch and 3 none. The one cycle
in a session that ends by itself is a single call repeated 300 times through 307 interrupts.

Disposition: the wall has two causes on this model and a lever for one says nothing about the other. A thinking
budget acts on thought (section below, no gain); a cycle interrupt could act only on the thinking-off cell, where 13
unresolved wall sessions of 300 are in a cycle. Not run.

## Qwen4-35B-A3B: a thinking budget of 8,192 or 4,096 tokens does not move the commonly failed set, 41 and 38 of 68 against 39 (2026-12-15)

The 68 instances and server settings of the hard-set baseline (two sections below), 4 sessions, with
`--enable-strict-thinking` and `SGLANG_MAX_THINK_TOKENS=8192`
([`hard-b8k/`](qwen4-35b-a3b-fp8/settings-tuning-2026-12-15/hard-b8k/)). An experiment cell.

| Cell, same 68 instances | Resolved | Ended at the wall | Empty patch at the wall | Median session seconds | Output tokens per session | Output tok/s per session |
|---|---|---|---|---|---|---|
| no budget | 39 | 29 | 13 | 1,313 | 67.9K | 61.1 |
| budget 8,192 | 41 | 26 | 12 | 1,489 | 80.7K | 60.4 |
| budget 4,096 (Dec 18, with patch 171) | 38 | 18 | 10 | 1,154 | 64.8K | 60.9 |

Paired, 12 instances resolve only with the budget and 10 only without it (sign test p 0.83). 22 of the 68 change
outcome between the two runs, and the baseline has no repeat to say how many would without any change of setting.

The budget does what it is built to do. 152 thoughts in 35 sessions were closed at 8,192 tokens, none ran past it, 151
of the 152 were followed by a complete tool call (bash 85, read 40, grep 11, eval 5, edit 3, write 3, other 4), and no
answer repeats `</think>`. It does not give the stalled sessions their time back:

| Turns with a thought of 8,192+ tokens | no budget | budget 8,192 |
|---|---|---|
| Turns (sessions) | 88 (34) | 152 (35) |
| Share of request time | 29 % | 26 % |
| In sessions that end at the wall with an empty patch: sessions with one, median per session | 13 of 13, 3 | 12 of 12, 7 |

A session whose thought is cut starts another long one: 29 of the 93 runs of forced closes are two to six turns in a
row, 16 sessions have five or more forced closes, and in those 16 the forced turns are 42 % to 72 % of the request
time (136 s per forced turn). Sessions with the budget write more tokens (80.7K against 67.9K) over more turns (48
against 44) at the same speed. By outcome ([`transitions.json`](qwen4-35b-a3b-fp8/settings-tuning-2026-12-15/hard-b8k/transitions.json)):
7 of the baseline's 13 empty-patch wall endings resolve under the budget, and 8 sessions that ended another way
without it end at the wall with an empty patch under it.

**A budget of 4,096** ([`hard-b4k/`](qwen4-35b-a3b-fp8/settings-tuning-2026-12-15/hard-b4k/), Dec 18, after patch 171,
which the baseline predates): 9 instances resolve only with it and 10 only without (p 1.00). It cuts the wall
endings from 29 to 18: of the baseline's 29, the budget resolves 15 (the baseline 9) and 12 still end at the wall.
451 thoughts in 59 sessions were closed at 4,096 tokens, 450 of them followed by a complete tool call; sessions run
more turns (50 against 44) for slightly less output. Fewer sessions reach the wall, and more finish on their own with
a patch that fails (14 against 9).

Disposition: the budget stays an opt-in runtime setting and is not a preset default; neither 8,192 nor 4,096 moves
the resolve count on the 68.

## Qwen4-35B-A3B: runaway thoughts are sampling luck; samplers stay inside the noise, a per-turn thinking budget closes them into a tool call (2026-12-15)

24 turns of the hard-set baseline lane (section below) where the thought ran past 8,000 tokens, replayed from the
request log's exact token ids (prompts of 36K to 126K tokens), 3 samples per arm at 8 concurrent requests, plus 8
ordinary turns and 8 edit or write turns at 2 samples per arm
([`replay-sweep/`](qwen4-35b-a3b-fp8/settings-tuning-2026-12-15/replay-sweep/)). Two boots of the shipped preset: plain
for the sampler arms, and `--enable-strict-thinking` with an unlimited server budget so that a per-request
`max_thinking_tokens` acts.

| Sampler arm, 72 samples | Thought of 8,000+ tokens | Against baseline, paired over prompts (95 %) | Complete tool call | CJK text |
|---|---|---|---|---|
| preset as shipped | 19 | | 65 | 0 |
| presence penalty 0.5 | 20 | +1 point (-10 to +13) | 61 | 1 |
| presence penalty 1.0 | 18 | -1 point (-13 to +11) | 68 | 0 |
| presence penalty 1.5 | 11 | -11 points (-24 to +1) | 65 | 0 |
| temperature 0.7 | 22 | +4 points (-8 to +17) | 60 | 0 |
| temperature 0.7, presence penalty 1.0 | 10 | -13 points (-22 to -1) | 66 | 1 |
| repetition penalty 1.05 | 16 | -4 points (-15 to +10) | 66 | 0 |
| frequency penalty 0.3 | 1 | -24 points (-36 to -13) | 62 | 9 |

Every one of the 24 turns ran away in the lane, and re-sampled at the lane's own settings 19 of 72 do: 2 of the 24
prompts run away in half or more of their samples over all arms, 4 never do in 24 samples. The stall is a draw, not a
property of the prompt. Four arms that are the same setting below 8,192 tokens give the size of that draw: thoughts of
8,192+ tokens in 19 (plain boot), 18 (strict boot, no budget), 23 (budget 8,192) and 12 (budget 16,384) of 72. The
presence penalty and temperature arms (10 to 22) sit inside that spread. Frequency penalty is outside it and drifts
into CJK text.

| Budget arm, 72 samples | Thought reached the budget | Complete tool call after a forced close | Complete tool call, all samples | Mean seconds per sample |
|---|---|---|---|---|
| no budget (strict boot) | | | 65 | 113 |
| 4,096 | 41 | 41 of 41 | 72 | 73 |
| 8,192 | 23 | 23 of 23 | 72 | 101 |
| 16,384 | 3 | 3 of 3 | 72 | 102 |
| 8,192, presence penalty 1.5 | 12 | 11 of 12 | 71 | 95 |
| 16,384, presence penalty 1.0 | 2 | 2 of 2 | 72 | 119 |

After a forced close the model writes a short conclusion and a tool call (median 155 tokens after the thought): bash
52, read 11, grep 8, edit 8, web search 1, none 1 of 81. 2 of the 81 repeat `</think>` at the start of the answer text.
Identifiers in the tool call that the prompt never shows stay at the unbudgeted rate (2.9 % to 4.6 % by arm against
4.5 %). None of the
448 ordinary and edit samples reached a budget. The no-budget arm stops at a 12,000-token output cap (7 of 72 unclosed
there), so its seconds understate what the lane pays, where a thought can run to the 32,000-token output limit. The
strict filter costs no speed: same prompts, no budget, 46.3 tok/s per sample on the plain boot and 45.6 on the strict
boot (per-prompt ratio median 0.99).

Where a budget would act in the lane (`budget_by_outcome.py`, request seconds of each of the 68 sessions split by
token shares):

| Outcome at 4 sessions | Sessions | Median longest thought | Request time on thought past 8,192 tokens | Sessions that would get back 3+ minutes |
|---|---|---|---|---|
| resolved, finished | 30 | 5,504 | 2 % | 1 |
| unresolved, finished | 9 | 4,307 | 0 % | 0 |
| resolved, at the wall | 9 | 17,613 | 19 % | 5 |
| at the wall, wrong patch | 7 | 14,367 | 15 % | 3 |
| at the wall, empty patch | 13 | 32,000 | 26 % | 11 |

A projection of time, not of outcomes.

Disposition: no sampler default is adopted for this model. The 68 instances with a server thinking budget
(`--enable-strict-thinking`, `SGLANG_MAX_THINK_TOKENS`) of 8,192 are the section above.

## Qwen4-35B-A3B on SWE-bench Lite: thinking's wall losses follow per-session speed; the commonly failed set resolves 39 of 68 at 4 sessions (2026-12-15)

The 68 instances Qwen4 commonly fails with thinking on (failed in both 6-session thinking lanes, or failed at the wall
in one, and thinking off or another local model resolves them) re-run at the MTP lane's settings with 4 sessions on the
server instead of 6 ([`qwen4-35b-a3b-fp8/settings-tuning-2026-12-15/`](qwen4-35b-a3b-fp8/settings-tuning-2026-12-15/)):

| Cell, same 68 instances | Sessions | Output tok/s per session | Output tokens per session | Ended at the wall | Resolved |
|---|---|---|---|---|---|
| thinking, no draft (the 153 lane) | 6 | 34 | 56.7K | 53 | 11 |
| thinking, MTP (the 162 lane) | 6 | 47 | 72.4K | 41 | 25 |
| thinking, MTP, fresh run | 4 | 61 | 67.9K | 29 | 39 |
| thinking off, MTP (the 166 lane) | 4 | 56 | 23.1K | 21 | 38 |

Rates and token counts are session medians from the agent's own records. A thinking session on these instances writes
57K to 72K tokens whatever the load (90 % of them thought); the server's speed per session decides whether that fits
inside the 30-minute wall. The 162 against 166 comparison in the section below was therefore at unequal load (thinking
at 6 sessions, thinking off at 4) and does not rank the thinking switch.

Limits: the 68 were selected on failing at 6 sessions, so part of the step from 25 to 39 is regression to the mean (the
36 instances that passed one of the two 6-session lanes resolve 27, the 32 that failed both resolve 12); the rates and
token counts are not subject to it. Thinking off was part of the selection, so its 38 is biased upward. The unselected
comparison is the 300 instances with thinking on at 4 sessions, not run.

Where the time goes at 4 sessions (`think-lengths.json`, 3,240 turns): thoughts over 8,192 tokens are 2.7 % of turns
and 29 % of request time. A thinking budget of 8,192 tokens would remove 14 % of generated tokens (88 turns in 34 of 68
sessions), a budget of 4,096 would remove 27 %.

Disposition: lanes that compare thinking settings on this model run at one session count. The sampler and
thinking-budget replay on the stalled turns of this lane is the section above.

## Qwen4-35B-A3B on SWE-bench Lite: thinking leads where it finishes and loses the lane at the wall; effort `low` is not a lever (2026-12-14)

The thinking lane (162 of 300) and the thinking-off lane (166) split by how the thinking session ended
([`qwen4-35b-a3b-fp8/thinking-vs-off-2026-12-14/`](qwen4-35b-a3b-fp8/thinking-vs-off-2026-12-14/)). The two lanes ran
at different session counts (thinking 6, thinking off 4), so the wall rows mix the thinking switch with server load; the
section above separates them:

| Thinking session | Instances | Resolved, thinking | Resolved, thinking off | Only thinking / only off | p |
|---|---|---|---|---|---|
| finished before the wall | 218 | 142 | 135 | 15 / 8 | 0.21 |
| hit the wall | 82 | 20 | 31 | 6 / 17 | 0.035 |
| hit the wall, no patch | 43 | 0 | 13 | 0 / 13 | < 0.001 |
| hit the wall, patch written | 39 | 20 | 18 | 6 / 4 | 0.75 |

The 43 sessions without a patch deliberate instead of acting: 39 never call an edit tool, the median session carries
73K reasoning tokens, 19 hold one thought of 20K tokens or more, thoughts of 8K tokens or more take 43 % of their
generation time, and 8 turns run to the 32,000-token output limit inside a thought that repeats "let me just make the
tool call". A finished thinking session reaches its first edit after a median 289 s against 52 s with thinking off.

Effort `low` does not shorten this. Greedy, three reasoning prompts, the server default effort set to `low` (patch 170):
reasoning characters 43,632 at `low` against 45,431 at `high`; the hardest prompt spends all 12,000 tokens on thought at
either effort without an answer. The low-effort lane's gate asked for under 0.8x and did not start the 300 instances.

What the reasoning is about (`reasoning-focus.json`): by sentence keywords 88 to 90 % of reasoning text is on the code,
3 to 5 % names hidden tests or the benchmark, 5 % tries to remember the upstream fix and 1 % is about the environment,
the same in sessions that finish and sessions that stall. Keywords undercount: of 16 random 700-character windows read by
hand from the stalled sessions' long thoughts, 8 work the code and 8 guess what the hidden test checks or what the
upstream patch was, and all 183 thoughts of 8K tokens or more carry at least one such cue. 262 of 300 thinking sessions
(189 with thinking off) call `web_search` for the upstream fix; all 556 calls fail on name resolution, so the sandbox
held. Community reports describe the same stall on this model (discussion 123 on the model's Hugging Face page: oh-my-pi,
FP8, 5 of 20 replays end in thought; presence penalty 1.5 with a thinking budget gave 0 of 20).

Disposition: effort does not change session shape on this model; the thinking switch does, and so does the session
count (section above). Open: a per-turn thinking cap as an experiment cell (`max_thinking_tokens` per request, or
`--enable-strict-thinking` with `SGLANG_MAX_THINK_TOKENS` as the server default).

## Qwen4-35B-A3B: DFlash2 serves through upstream's layer taps and does not replace the MTP draft; the tap port is not carried (2026-12-14)

Upstream's capture of the draft's five target layers (PR 55681 in sgl-project/sglang) ported onto a dev tree; DFlash2
at block 4 (v1.0.0 verifies at most 4 draft tokens) against the MTP draft at 2 steps. [Receipt](qwen4-35b-a3b-fp8/thinkoff-replay-dflash-2026-12-11/summary.json).

| arm | greedy accept, tokens per verify | ms per cycle (35 / 7K / 58K) | agent turns, tok/s per stream | total tok/s at 1 / 4 / 8 requests | pool tokens |
|---|---:|---:|---:|---:|---:|
| MTP, live tree | 2.30 | 24.7 / 25.0 / 25.2 | 44.4 | 89 / 263 / 374 | 333,760 |
| MTP, dev tree | 2.28 | 24.7 / 25.0 / 25.2 | 36.4 | 87 / 266 / 379 | 333,760 |
| DFlash2, dev tree | **2.64** | 27.2 / 28.7 / 28.8 | 39.7 | **101** / 286 / 396 | 298,944 |

- DFlash2 accepts 15 % more tokens per verify, costs 3 ms more per cycle and 35K tokens of pool, and passes
  capabilities 4 of 4. Single-stream tok/s in the canonical sweep is 4 to 12 % lower, the concurrency probe 1 to
  20 % higher.
- Round 1 was not a result: the first boots of DFlash2 and of dev-tree MTP both died of an out-of-memory error in
  prefill (the MTP one when the six-session replay followed a 197K row), and the live tree had not been put through
  that sequence. Greedy text does not repeat between two boots of the same tree, so the port cannot be checked
  by text identity; accept length is equal across trees (2.30, 2.31, 2.28). Agent-turn speed differs by 22 %
  between two MTP boots, more than the draft difference.

Round 2 (2026-12-14, five boots; "deep sequence" is the 197K row followed by the six-session replay;
[receipt](qwen4-35b-a3b-fp8/thinkoff-replay-dflash-2026-12-11/round2-summary.json)):

| arm | boots that served | greedy accept | one stream, tok/s at 35 / 7.3K / 58K / 197K input | total tok/s at 8 requests | pool tokens |
|---|---:|---:|---:|---:|---:|
| MTP, live tree, deep sequence | 1 of 1 | 2.27 | 89.1 / 84.8 / 84.8 / 86.2 | 378 | 333,760 |
| MTP, dev tree, deep sequence | 1 of 1 | 2.30 | 86.6 / 89.2 / 80.8 / 85.3 | 366 | 333,760 |
| MTP, dev tree | 1 of 1 | 2.31 | 86.7 / 88.6 / 87.5 | 351 | 333,760 |
| DFlash2, dev tree | 1 of 2 | **2.65** | 76.8 / 78.1 / 78.6 | **399** | 298,944 |

- The tap port does not cause the out-of-memory errors: MTP on the dev tree passed the deep sequence with the live
  tree's accept length and cycle time (24.7 to 25.5 ms).
- DFlash2 is short of memory: over both rounds 2 of its 4 boots died in prefill at the same point (about 27 prefill
  batches in, a chunk of 5.6K to 7.9K tokens, one card 128 MiB short), with 4.23 GB free at boot against 4.70 GB for
  MTP. A larger reserve would shrink its pool further.
- Where it serves, DFlash2 accepts 15 % more tokens per verify at 3 ms more per cycle: one stream is 7 to 12 %
  slower than the mean of the three MTP boots, and total throughput at 8 requests is 5 to 14 % higher.
- **Disposition.** DFlash2 is not adopted: the target here is one stream at long context, where MTP is faster,
  holds a 35K-token larger pool and boots every time. The tap port is not captured as a patch: nothing served on
  this rig uses it, and the change is on upstream main (commit `0f853ba6`), so it arrives with the next rebase.

## Extend attention on an fp8 cache: Triton's software fp8 casts were most of the prefill cost; gfx12 casts and a bf16 K scratch keep the output and halve north-mini's prefill (patch 172, 2026-12-19)

Issues #18, #24 and #36. Receipts: [`profiling/extend-fp8-cast-2026-12-19/`](profiling/extend-fp8-cast-2026-12-19/)
(kernel JSON, serving JSON per boot, job scripts).

- **Cause.** Triton 3.6 lowers the fp8 e4m3 -> bf16 cast, and the f32 -> fp8 cast of the probabilities, to integer
  sequences on gfx1201 (`v_and` / `v_cndmask` / `v_lshr`; no `v_cvt_*fp8` in any cached extend or decode kernel),
  although gfx12 has the conversion instructions. The extend kernel's prefix walk repeats the K cast for every
  query tile and every query head of a group. At laguna's per-rank shape the kernel took 29.2 ms on an fp8 pool
  (bf16 QK upcast) against 8.0 ms on a bf16 pool (512 new rows behind 64K).
- **The casts in hardware** (inline asm, `v_cvt_f32_fp8` for K, `v_cvt_pk_fp8_f32` for the probabilities) are bit
  for bit Triton's: all 256 codes, and every f32 bit pattern from 0 to 1.0 (1.07 billion values).
- **Kernel, one card, 512 / 2,048 / 8,192 new rows behind 64K and 192K** (time against the served kernel; "same" is
  a bit-identical output, error is relative L2 against fp32 attention over the same operands):

| shape (per rank) | hardware casts | + bf16 K scratch | + bf16 K and V scratch | fp8 QK dot |
|---|---|---|---|---|
| north-mini 16/2/128, fp8 QK off | 0.44-0.51x, same | **0.30-0.34x, same** | 0.25-0.31x, error 0.0023 vs 0.026 | 0.30-0.36x, error 0.029 |
| flint 16/2/128, fp8 QK on | 0.84-0.87x, same | n/a | 0.88-0.91x (0.83-0.85x with exp2), error 0.0023 vs 0.029 | served |
| nemotron-omni 16/1/128, fp8 QK on | 0.84-0.87x, same | n/a | 0.86-0.92x, error 0.0023 vs 0.030 | served |
| qwen36-27b / -moe, head dim 256, fp8 QK on | 0.90-0.99x, same | n/a | 0.91-1.36x (slower beyond 512 rows) | served |

  The gather costs 0.1 to 7 % of the served kernel's time. Most of the served kernel's error against fp32 is the
  cast of the probabilities to fp8 for the P.V dot. Under the fp8 QK dot a bf16 K changes the arithmetic, so the
  scratch is only a same-output change where the fp8 QK dot is off.
- **Serving, north-mini as shipped, six boots** (control, casts, casts + K scratch, the same three in reverse;
  [driver log](profiling/extend-fp8-cast-2026-12-19/north-mini-cast-serving/driver.log)):

| | control | hardware casts | + bf16 K scratch |
|---|---:|---:|---:|
| cold prefill, 58,587 / 175,507 tokens | 15.9 / 105.4 s | 11.3 / 63.1 s | **9.5 / 48.2 s** |
| turn of 512 / 2,048 / 8,192 tokens behind 59K | 296 / 590 / 2,118 ms | 210 / 406 / 1,351 ms | 193 / 346 / 1,088 ms |
| turn of 512 / 2,048 / 8,192 tokens behind 176K | 715 / 1,426 / 5,214 ms | 462 / 902 / 2,957 ms | 430 / 730 / 2,222 ms |
| decode at 128 / 175K tokens | 72.4 / 58.7 tok/s | 72.0 / 58.6 | 71.8 / 58.6 |

  Greedy replies to cold 31K and 126K prompts are byte-identical on all six boots; capabilities pass on the three
  that apply to a text model; no faults or out-of-memory errors. The bit-identical path is as fast as the fp8 QK dot
  that #36 held over a needle cell, without changing a token.
- **Serving, flint as shipped** (fp8 QK on, so only the probability cast changes; control, casts, casts, control):
  cold prefill 9.33 -> 8.79 s at 58K and 49.4 -> 44.2 s at 175K; a 2,048 / 8,192-token turn behind 176K 793 /
  2,248 -> 718 / 2,000 ms; decode 50.4 / 43.9 tok/s at 14 / 175K tokens on both arms; greedy replies at 31K and 126K
  byte-identical on all four boots.
- **Serving, nemotron-omni as shipped** (fp8 QK on; control, casts, casts, control): cold prefill 5.90 -> 5.67 s
  at 59K and 26.9 -> 24.7 s at 176K; a 2,048 / 8,192-token turn behind 176K 564 / 1,589 -> 524 / 1,433 ms; decode
  94.0 / 86.4 tok/s at 28 / 176K tokens on both arms; capabilities 5 of 5 on every boot; greedy replies at 33K and
  134K byte-identical on all four boots.
- **GPU unit test** (`scripts/test/test_extend_fp8_cast.py`, the live tree): the casts and the K scratch are
  bit-identical to the kernel without them at head dim 128 and 256, with sinks, with sinks and a 513-token window,
  over a scattered two-sequence prefix; under the fp8 QK dot the casts are bit-identical and every scratch arm lands
  closer to fp32. 32 of 32 pass ([log](profiling/extend-fp8-cast-2026-12-19/kernel/patch172-unit.txt)).
- **Base-2 softmax** (`USE_EXP2`, gated to gfx95 shapes): kernel 0.78-0.87x on the upcast shapes, 0.95-1.03x under
  the fp8 QK dot or a bf16 cache; on north-mini serving (two boots per arm, both orders) cold prefill 105.4 -> 99.5 s
  at 175K and an 8,192-token turn behind 176K 5.23 -> 4.88 s, decode unchanged. It changes the arithmetic (max
  difference 6e-5), and was measured before the casts above; not adopted.
- **Software pipelining** (`num_stages` 2 for the K/V loads): 1.1-1.5x slower at head dim 128 and 4-7x at 256 on
  every shape. Not adopted.
- **Base-2 softmax on top of patch 172** ([kernel](profiling/extend-fp8-cast-2026-12-19/kernel/exp2-on-172-6615.json)):
  north-mini's served path (casts + K scratch) 0.30-0.34x -> 0.29-0.33x of the old kernel, flint and nemotron-omni's
  (casts) 0.82-0.85x either way, qwen36 mixed. Most of its earlier gain was the casts; a 3-4 % kernel gain on one
  preset does not pay for an arithmetic change. Not adopted (#24).
- **A more accurate prefill does not move the ~198K recall boundary (#13).** The bf16 K and V scratch
  (`SGLANG_EXTEND_BF16_GATHER=kv`, about 12 times closer to fp32 attention than the served kernel) against each
  preset as shipped, #13's protocol, four boots both orders
  ([receipts](validation/deep-probe-prekv-2026-12-19/)). North-mini: both needles at T=0.7 at 197,498 tokens 0 of
  12 on both arms; the greedy 164,612-token rung recalls LATE on the control and runs to the token limit without
  an answer on the K and V scratch (both boots each). Nemotron-omni: 2 of 12 against 4 of 12 sampled at 198,311
  tokens, greedy both needles at both rungs on both arms. The boundary is not the kernel's fp8 probabilities; the
  K and V scratch stays opt-in and north-mini keeps the K scratch.
- **Patch 173: the same casts in the split-KV prefix stages.** `verify_splitkv` (the <= 256-token turn route, the
  per-head verify) and `verify_gqa_rdna4` (qwen38's DSpark target verify) cast the probabilities to fp8 the same
  way. Kernel ([bench](profiling/extend-fp8-cast-2026-12-19/kernel/verify-fp8-cast-6612.json)): bit-identical,
  0.92-0.94x per qwen38 verify layer at 197K, 0.77-0.89x on flint's 16- / 64-row turn chunks, 0.92-0.97x on
  qwen36's. Serving, four boots per preset in both orders
  ([receipts](profiling/extend-fp8-cast-2026-12-19/splitkv-hwcvt-serving/)): qwen38 DSpark cycle at 197K 52.9 /
  52.8 -> 52.0 / 51.9 ms at the same accept length 3.54 (decode 69.9 -> 71.1 tok/s), equal at 24 and 7.3K tokens;
  flint's 16- to 256-token turns within the boot spread; greedy replies at 32K and 131K byte-identical on all
  eight boots. Adopted, default on for gfx120x (`SGLANG_SPLITKV_HWCVT=0` turns it off).
- **Patches 172 and 173 on the other fp8-cache Triton presets.** Both switches off against both on, four boots per
  preset in both orders ([receipts](profiling/extend-fp8-cast-2026-12-19/hwcvt-identity-serving/)). Greedy replies at
  32K and 131K byte-identical on all eight boots, capabilities 5 of 5 everywhere, decode within 0.3 %.
  Gemma 4 12B: cold prefill 52.9 -> 44.9 s at 58,749 tokens and 383 -> 310 s at 176,198; an 8,192-token turn
  behind 192K 18.7 -> 15.2 s, 2,048 tokens 5.97 -> 5.10 s. Qwen3.6-27B: cold prefill unchanged (173.5 s at
  175,403 tokens); 64-token turns behind 192K 439 -> 424 ms, longer turns within 1 %.
- **Gemma 4 12B prefill chunk 1024 -> 8192.** The preset had prefilled in 1,024-token chunks since the bring-up,
  with no recorded reason. Arms 1024 / 4096 / 8192, six boots in both orders
  ([receipts](profiling/extend-fp8-cast-2026-12-19/chunk-serving/)): cold prefill 44.9 / 44.6 -> 40.5 / 40.7 s at
  58,749 tokens and 310 / 307 -> 294 / 295 s at 176,198 (4096 in between); a turn of 2,048 / 8,192 new tokens behind
  176K 5.06 / 15.1 -> 4.99 / 14.6 s; decode at 128 tokens, the KV pool (1,812,543 tokens) and capabilities
  unchanged, no faults. The greedy 32K reply is byte-identical on all six boots. At 131K each chunk size gives its
  own reply, the same on both of its boots, since the chunk boundaries move the prefix splits. All three answer a
  word-arrangement problem from the corpus instead of the question, so the drift is not a quality difference.
  Adopted in the preset (`--chunked-prefill` overrides it).
- **Extend tile per head dim: patch 175.** On HIP the extend kernel took 64x64 tiles with 4 warps at every head dim.
  At 512 (Gemma 4's global layers, one or two KV heads per rank) the 64-row tile fills the card's LDS. Kernel sweeps
  at served per-rank shapes ([d512](profiling/extend-fp8-cast-2026-12-19/kernel/extend-tile-d512-6639z.json),
  [wide](profiling/extend-fp8-cast-2026-12-19/kernel/extend-tile-wide-6640z.json),
  `scripts/bench/extend_tile_sweep_bench.py`): a 64-key block keeps the reduction order, so any query-tile height
  with it is bit-identical, and 16 or 32 keys move the output by up to 6e-5.

| shape (per rank) | 16,64,4 | 16,32,4 | 16,16,4 | 32,32,4 |
|---|---:|---:|---:|---:|
| Gemma 4 12B / 31B global, 8/1 and 16/2 x 512 | 0.81-0.85x, same | 0.48-0.51x | 0.42-0.43x (12B) | 0.61-0.67x |
| Qwen3.6-27B / -MoE, 12/2 and 8/1 x 256, fp8 QK | 0.99-1.17x | 1.00-1.40x | 1.08-1.57x | 0.72-0.83x |
| north-mini / flint / nemotron-omni, head dim 128 | 1.8-4.8x | 1.8-2.5x | 2.0-3.7x | 1.2-1.8x |

  Gemma 4 12B serving, preset as shipped (chunk 8192), boots served / 16,16,4 / 16,64,4 / 16,64,4 / 16,16,4 / served
  ([receipts](profiling/extend-fp8-cast-2026-12-19/tile-serving/)):

| | 64,64,4 (served) | 16,64,4 | 16,16,4 |
|---|---:|---:|---:|
| cold prefill, 58,749 tokens | 41.0 / 41.0 s | 36.1 / 36.1 s | 25.8 / 25.8 s |
| cold prefill, 176,198 tokens | 298.9 / 299.0 s | 247.6 / 247.3 s | 156.5 / 156.5 s |
| turn of 2,048 / 8,192 tokens behind 176K | 5.01 / 14.85 s | 3.41 / 11.46 s | 2.22 / 7.10 s |
| decode at 128 tokens | 66.7 tok/s | 66.8 | 66.7 |
| greedy reply at 136K | reference | byte-identical | differs from char 407, same answer |

  Needle grid (64K / 160K x depth 0.25 / 0.75) 4/4 on every boot, capabilities 5/5, no faults. 16,64,4 is the gfx120x
  default at head dim 512 (patch 175; every Gemma 4 checkpoint has global head dim 512). 16,16,4 changes the
  arithmetic, so it went through a wider gate, boots served / 16,16,4 / 16,16,4 / served
  ([receipts](profiling/extend-fp8-cast-2026-12-19/tile16-gate/)): needles at 32K / 128K / 224K x depth 0.1 / 0.5 /
  0.9 9/9 on every boot (224K cold 402 -> 252 s, 128K 144 -> 94 s), and the 176K two-needle probe (greedy, two cold
  and four cached samples at T=1.0, top-p 0.95, top-k 64) recalled both needles 7/7 per boot in both arms.
  Adopted in the gemma4-12b preset (`EXTEND_TILE_BY_DIM`, empty restores 16,64,4).

  Gemma 4 31B (the local FP8 build, chunk 1024 as shipped), the same arms and gate in one job, boots served /
  16,16,4 / 16,16,4 / served ([receipts](profiling/extend-fp8-cast-2026-12-19/tile16-gate/gemma4-31b/)):

| | 64,64,4 (served) | 16,16,4 |
|---|---:|---:|
| cold prefill, 58,749 tokens | 90.68 / 90.30 s | 64.11 / 63.85 s |
| cold prefill, 124,815 tokens | 336.7 / 335.0 s | 217.2 / 217.0 s |
| turn of 2,048 / 8,192 tokens behind 117K | 5.40 / 20.06 s, 5.39 / 20.03 s | 3.51 / 12.40 s, 3.51 / 12.41 s |
| decode at 26 tokens | 21.13 / 21.18 tok/s | 21.11 / 21.20 tok/s |
| needles 32K / 96K / 124K x depth 0.1 / 0.5 / 0.9 | 9/9, 9/9 (124K 346 s) | 9/9, 9/9 (124K 224 s) |
| 125K two-needle probe, greedy + 2 cold + 4 cached at T=1.0 | 7/7, 7/7 | 7/7, 7/7 |
| greedy probe reply at 125K | reference | identical on both boots |

  Capabilities 5/5, no faults. Adopted in the gemma4-31b preset (`EXTEND_TILE_BY_DIM`, empty restores 16,64,4).

  Qwen3.6-27B FP8 at head dim 256 (its full-attention layers), 32,32,4 against the served 64,64,4, boots served /
  32,32,4 / 32,32,4 / served ([receipts](profiling/extend-fp8-cast-2026-12-19/tile256-serving/)):

| | 64,64,4 (served) | 32,32,4 |
|---|---:|---:|
| cold prefill, 58,483 tokens | 40.17 / 40.23 s | 38.19 / 38.18 s |
| cold prefill, 175,403 tokens | 173.4 / 173.9 s | 157.2 / 157.3 s |
| turn of 2,048 / 8,192 tokens behind 176K | 2.22 / 7.80 s, 2.14 / 7.80 s | 1.96 / 6.66 s, 1.94 / 6.66 s |
| decode at 22 / 175K tokens | 17.40 / 15.99, 17.40 / 15.98 tok/s | 17.40 / 15.99, 17.38 / 15.97 tok/s |
| greedy reply at 34K / 138K | reference | differs from char 584 / 77, same on both boots |

  The quality gate, boots served / 32,32,4 / 32,32,4 / served
  ([receipts](profiling/extend-fp8-cast-2026-12-19/tile256-gate/)): needles at 32K / 128K / 224K x depth 0.1 / 0.5 /
  0.9 9/9 on every boot (224K cold 259 -> 232 s, 128K 115 -> 106 s), and the 176K two-needle probe (greedy, three
  cold and four cached samples at T=1.0, top-p 0.95, top-k 20, thinking off) recalled both needles 8/8 per boot in
  both arms; capabilities 5/5, no faults. Adopted in the qwen36-27b preset (`EXTEND_TILE_BY_DIM`, empty restores
  64,64,4).

  Qwen3.6-35B-A3B (the preset's AWQ build, chunk 8192), the same arms and gate in one job, boots served / 32,32,4 /
  32,32,4 / served ([receipts](profiling/extend-fp8-cast-2026-12-19/tile256-serving/qwen36-moe/)):

| | 64,64,4 (served) | 32,32,4 |
|---|---:|---:|
| cold prefill, 58,483 tokens | 11.69 / 11.68 s | 10.84 / 10.84 s |
| cold prefill, 175,403 tokens | 57.67 / 57.27 s | 49.84 / 49.80 s |
| turn of 2,048 / 8,192 tokens behind 176K | 1.09 / 2.81 s, 1.09 / 2.83 s | 0.97 / 2.50 s, 0.84 / 2.46 s |
| decode at 22 / 175K tokens | 78.4 / 66.9, 78.4 / 66.9 tok/s | 78.6 / 66.8, 78.0 / 66.8 tok/s |
| greedy reply at 34K / 138K | reference | differs from char 155 / 77, same on both boots |
| needles 32K / 128K / 224K x 3 depths | 9/9, 9/9 (224K 89 s) | 9/9, 9/9 (224K 76 s) |
| 176K two-needle probe, greedy + 2 cold + 3 cached at T=1.0 | 6/6, 6/6 | 6/6, 6/6 |

  Capabilities 5/5, no faults. Adopted in the qwen36-moe preset (`EXTEND_TILE_BY_DIM`, empty restores 64,64,4).

  Qwen3.8-27B (chunk 4096, DSpark) and Qwen4-35B-A3B (chunk 8192, MTP) at the same per-rank shape do not gain: jobs
  6654 / 6655, the same arms and gate, boots served / 32,32,4 / 32,32,4 / served
  ([receipts](profiling/extend-fp8-cast-2026-12-19/tile256-serving/)). Not adopted on either preset.

| | Qwen3.8 64,64,4 | Qwen3.8 32,32,4 | Qwen4 64,64,4 | Qwen4 32,32,4 |
|---|---:|---:|---:|---:|
| cold prefill, 58K tokens | 22.89 / 22.88 s | 22.90 / 22.90 s | 9.62 / 9.59 s | 9.63 / 9.59 s |
| cold prefill, 175K tokens | 84.72 / 84.68 s | 84.87 / 84.64 s | 29.97 / 29.92 s | 30.02 / 30.01 s |
| turn of 2,048 tokens behind 176K | 1.23 / 1.22 s | 1.59 / 1.20 s | 0.44 / 0.46 s | 0.44 / 0.45 s |
| turn of 8,192 tokens behind 176K | 3.38 / 3.38 s | 3.37 / 3.36 s | 1.01 / 1.05 s | 1.01 / 1.04 s |
| decode at 175K | 97.4 / 97.7 tok/s | 97.5 / 97.4 | 90.5 / 96.2 | 93.6 / 93.4 |
| needles 32K / 128K / 224K x 3 depths | 9/9, 9/9 | 9/9, 9/9 | 9/9, 9/9 | 9/9, 8/9 |
| 176K two-needle probe (6 per boot) | 6/6, 6/6 | 6/6, 6/6 | 6/6, 6/6 | 6/6, 6/6 |

  Qwen3.8's greedy replies at 34K and 138K are identical on all four boots; its 64-token decode reads 79.0 tok/s on
  the 32,32,4 boots against 70.0 because the greedy text differs there (23 verify passes for 80 tokens against 26;
  the per-pass gap is 43.5 ms on every boot), not because a pass got faster. Qwen4's greedy replies differ on every
  boot, the two served boots included.
- **Decode split cap 128 on nemotron-omni** (one KV head per rank, so 64 splits are 64 programs on 64 CUs; kernel
  0.74-0.81x at 174-246K, [bench](profiling/extend-fp8-cast-2026-12-19/kernel/decode-splits-6613.json), slower for
  every two-KV-head shape). Serving, four boots both orders
  ([receipts](profiling/extend-fp8-cast-2026-12-19/nemotron-split-cap-serving/)): 84.4 / 84.2 -> 85.5 / 85.4 tok/s
  at 198K and 82.7 / 82.8 -> 84.4 / 84.3 at 220K, but 93.2 / 93.0 -> 92.3 / 92.4 at 7.4K and 90.8 / 90.6 -> 90.2 /
  90.2 at 59K; capabilities and both deep needles equal. The split heuristic already reaches the cap from a few
  thousand tokens, so the cap trades mid-depth for depth. Not adopted.
- **The 128-row split-KV tile** (#24): Triton 3.6 no longer stalls on it; offline it compiles in 33 s (combine stage,
  head dim 128) and 76 s (256), spilling 4,201 / 8,865 registers against 732 / 1,955 at 64 rows
  ([compile](profiling/extend-fp8-cast-2026-12-19/kernel/row128-compile-offline.json),
  `scripts/bench/splitkv_tile_compile_check.py`). Timed, one 128-row call against two 64-row calls on flint's shape
  is 0.92-1.14x, and at head dim 256 it needs 128 KB of shared memory, twice the card's 64 KB
  ([timing](profiling/extend-fp8-cast-2026-12-19/kernel/row128-6619.json)). The route keeps 64-row chunks.
- **Decode attention is not cast-bound** ([kernel](profiling/extend-fp8-cast-2026-12-19/kernel/decode-fp8-cast-6610.json)):
  the same hardware cast for V in the grouped decode kernel is bit-identical and 0.94-1.08x (slower on
  nemotron-omni). One decode step's attention reads fp8 pools at 290-515 GB/s against 450-580 for bf16 pools of
  twice the bytes, so the fp8 kernel is bound by latency and occupancy, not by the cast. Not adopted.
- **Decode tile of the grouped kernel** (served BLOCK 32, 4 warps, waves_per_eu 1;
  [kernel](profiling/extend-fp8-cast-2026-12-19/kernel/decode-tile-6634.json)): waves_per_eu 2 is bit-identical and
  BLOCK 64 changes the output by up to 3e-5. BLOCK 64 reads 0.87x at nemotron-omni's one-KV-head shape at 246K and
  0.89-1.02x at the other shapes and depths. Nemotron-omni serving, six boots (served, wpe 2, BLOCK 64 + wpe 2, both orders;
  [receipts](profiling/extend-fp8-cast-2026-12-19/nemotron-decode-tile-serving/)): wpe 2 alone is level everywhere.
  BLOCK 64 decodes 83.4 / 83.6 -> 84.3 / 84.3 tok/s at 198K and 82.6 / 82.8 -> 85.3 / 85.0 at 220K, level from 128
  tokens to 58K, capabilities 5/5. Greedy replies at 33K and 134K differ from char 253 / 283. #13's protocol
  on four boots (served, BLOCK 64, BLOCK 64, served): the greedy probe recalls both needles at 165K and 198K and only
  the numbers at 220K on every boot. At T=0.7 at 198K both needles came back in 3 of 12 samples against 1 of 12, noise
  at that boundary. A 1-3 % decode gain past 198K on one preset does not pay for an arithmetic change (the same
  call as base-2 softmax). Not adopted.
- **Disposition.** Patch 172: the hardware casts are on by default on gfx120x (`SGLANG_EXTEND_HWCVT=0` turns them
  off); the bf16 K scratch is on for north-mini (`EXTEND_BF16_GATHER=0` turns it off). The bf16 K and V scratch,
  more accurate and faster on the head-dim-128 presets under the fp8 QK dot, is an opt-in that needs a quality gate
  before any preset takes it.

**Mistral 5 Nano 95B-A7B on SGLang, bring-up (#82).** First coherent serving on two R9700: the upstream
`mistral_large_5` model with its gfx950 enablement applied on v1.0.1, plus a packed MXFP4 W4A16 Triton expert kernel
(gfx1201 has no microscaling dot), a PyTorch index scorer in place of AITER, and the trunk from the stored BF16
weights ([patches and notes](../experiments/21-mistral5-nano/), [receipts](mistral5-nano/)). TP=2, eager, BF16 KV,
no MTP, text-only: 19.1 / 15.2 / 15.0 tok/s at 27 / 7.3K / 22K input tokens; basic, tool call and thinking pass.
Same cards, vLLM ROCm branch: 27.7 tok/s without MTP at all three depths, 55.1 / 53.0 at 7.3K / 22K with MTP
depth 3. With the vision tower loaded the state cache does not fit (0.84 GiB left per card). Open: decode graphs,
a Triton index scorer, MTP, FP8 KV, vision, 262K context.

**Mistral 5 Nano at 262K context with a decode graph (#82).** A 270,336-token pool fits text-only with no offload
once the recurrent-state cache is cut from 88 to 24 slots (13.5 MB per slot). The PyTorch index scorer was the
limit at depth: it ran out of memory during a 117K prefill and cost 1.7-3.6 ms per attention layer at decode. A
Triton scorer (FP8 keys read in place through the page table, hardware FP8 cast) and a two-pass radix select replace
it at 0.02-0.04 ms and 0.09 ms per row, and with a fixed score width decode captures into a graph on gfx1201
([patch 0003, tests](../experiments/21-mistral5-nano/), [receipts](mistral5-nano/sglang-262k/)). TP=2, no MTP,
text-only, single stream, at 27 / 29K / 117K / 205K input tokens: eager BF16 KV 18.6 / 18.5 / 13.9 / 13.5 tok/s;
decode graph BF16 KV 38.0 / 37.1 / 37.5 / 36.9; decode graph FP8 KV 37.5 / 36.3 / 36.3 / 35.7. Cold prefill at 58K:
1,762 / 1,769 / 1,521 tok/s. Greedy chat probes are byte-identical between the eager and graph BF16 arms. FP8 KV
frees about 1 GiB per card (1.93 against 0.97 GiB free after graph capture) and costs 14 % of prefill speed. The upstream ROCm path refuses graphs and FP8 KV on
every ROCm card; both gates now apply to gfx950 only. Needle recall at depth is not measured yet.

**Mistral 5 Nano MTP on gfx1201 (#82).** The checkpoint's MTP head runs on two R9700 with verify and draft decode
captured into graphs: the upstream fused Triton GDP kernels serve verify (their tests pass on one card), the
upstream MTP gate is limited to gfx950, and the sparse-attention page table is widened by the speculative tail
([patch 0004](../experiments/21-mistral5-nano/), [receipts](mistral5-nano/sglang-mtp-262k/)). TP=2, FP8 KV, 262K
context, single stream, 3 steps, at 27 / 29K / 117K / 205K input tokens: 49.2 / 56.9 / 58.2 / 57.5 tok/s against
37.5 / 36.3 / 36.3 / 35.7 without MTP; 1.9-2.6 tokens per verify, a 40 ms cycle. Two steps: 54.6 / 60.0 at 27 / 29K
(36 ms cycle). Eager MTP: 31.7 / 40.6. The first boots had a 63K pool: the draft's placeholder embedding was still
allocated when the pool was sized; adopting the target embedding first gives 244,096 tokens at mem fraction 0.965.
Greedy text is not repeatable on the FP8-KV server without MTP (two outputs in two flushed repeats for two of three
prompts, all correct), and it differs between boots and on a second MTP boot as well; cause open. The standard
launch environment of `scripts/common.sh` changes nothing measurable (37.8 / 36.8 and 37.7 / 36.7 tok/s at 27 / 29K
against 37.3 / 36.8 without it; prefill 1,517 / 1,516 / 1,516 tok/s at 58K;
[receipts](mistral5-nano/sglang-env-ab/)). **Mem fraction 0.965 with MTP has no margin**: at 117K input and deeper
the second card ends within 0.1 GiB of its memory (32,505 and 32,537 of 32,624 MiB in two runs). The first run
finished; the repeat stalled both ranks in its second 117K request with no kernel message and no out-of-memory
error, and the card stayed unusable for user space until `scripts/gpu_recover.sh`. The MTP rows at depth need a
lower memory fraction and a re-measurement before they describe a serving setting.

**Mistral 5 Nano: images read on the cards, greedy output is not repeatable, and where the time goes (#82).**
With the vision tower split across the ranks and resident (FP8 KV, mem fraction 0.95, a 98K pool) every content
probe passes: shape counts and colors, code word / heading / line count of a 1024x768 and a 1080p card, all 8
fields of a rendered settings dialog ([receipts](mistral5-nano/sglang-image/)). The allocator cache grew with each
image and the two-image request stalled at 32,512 of 32,624 MiB: the rank spins in `hipFree` inside PyTorch's
out-of-memory recovery and the watchdog ends the server, the same stall as MTP at mem fraction 0.965. A single
process filling one card to 88 MiB free gets a clean `OutOfMemoryError`, so the hang needs the serving setup.
Greedy decoding is not repeatable in any arm (eager or graph, FP8 or BF16 KV, with or without the launch
environment, MTP): 1 to 6 distinct outputs in 6 flushed repeats, a 0.06-0.11 logprob spread between runs that
produce the same text ([receipts](mistral5-nano/sglang-greedy-repeat/)); the cause is in the forward pass and open.
Profile per rank ([receipts](mistral5-nano/sglang-profile/)): a decode step is 3,341 launches (44 ms traced eager,
26.5 ms under the graph), 91 per MoE layer; a 1,024-token prefill chunk at 117K is 620 ms, of which the
wide-residual reads are 164 ms (101 batched BF16 matmuls of 1,024 one-row products at 1.6 ms), the expert GEMM
89 ms, the cross-card reduction 75 ms, the GDP state update 68 ms and index scoring and selection 81 ms. Fused
single-launch kernels for the read, write, clamped ReLU2 and expert activation are written and gated on bit
equality; the first GPU run passed the ReLU2 (all 65,536 BF16 inputs) and the expert epilogue (4.9 to 2.8 ms and
240 to 75 MiB of transients per 1,024-token call) and failed the read and write, which are being corrected.

**Mistral 5 Nano: the unsorted router top-k made greedy output non-repeatable; a stable sort fixes it (#82).**
A bit checksum of every stage of the forward pass, compared between identical flushed requests on an eager server,
puts the first difference at the first MoE layer: identical router logits, the same ten experts in another order
([bisect](mistral5-nano/sglang-greedy-repeat/bisect/)). `torch.topk(sorted=False)` on gfx1201 returns its
selection in an order that changes between identical calls, and the order is the order of the FP32 sum over the
expert outputs. It is not the all-reduce (RCCL shows the same spread), not the graph and not the KV dtype. With a
stable argsort in the router ([receipts](mistral5-nano/sglang-greedy-repeat/stable-router/)) 8 runs x 24 positions
at 28 prompt tokens and 6 x 12 at 3,029 have zero logprob spread, three prompts give one output each of 6, the
eager trace is identical stage by stage, eager and graph agree bit for bit, and the MTP server repeats too; the
control arm on the same tree with `torch.topk` has a spread of 0.05 / 0.27 and 2 / 4 / 5 distinct outputs. Upstream
has the stable sort for gfx950 on the logit-space route only; Nano routes in score space, so a switch on that
route alone changed nothing. MTP output is repeatable but not the output without MTP: logprobs differ by up to
0.035 from the second token on (the verify pass is not numerically the single-row decode pass). Five more
`torch.topk(sorted=False)` routers in `layers/moe/topk.py` serve other presets and are untested for this.

**Mistral 5 Nano: fused block kernels and the vision tower's dtype (#82).** One-launch kernels for the wide-residual
write, the clamped ReLU2 and the expert activation are bit-equal to their PyTorch chains and leave the served output
identical (tokens, logprobs, top-5). The fused read is the exact three-term sum rounded once; the rocBLAS BF16
matmul it replaces is not (22 of 70 million test elements differ), and swapping it moves served logprobs by up to
0.075 and changes two of three greedy texts, each side repeatable. The Pixtral tower in BF16 differs from the same
tower in FP32 on 11-17 % of the output tokens (cosine below 0.98) on a CPU as on the cards: BF16 arithmetic on
activations of 1e3 to 1e5, not a GPU operator. Receipts: `benchmarks/mistral5-nano/kernel-tests/`,
`benchmarks/mistral5-nano/sglang-fused-ops/identity/`.

**Mistral 5 Nano: 262K context passes the quality gate without MTP (#82).** Decode graph, FP8 KV, 270,336-token
pool, memory fraction 0.95: needles at 10 / 50 / 90 % of 32K, 131K and 229K prompts found 9 of 9, cold prefill
2,008 / 1,974 / 1,799 tok/s at 7K / 58K / 197K, cached turns on a 107K prefix re-read nothing, text capabilities
pass. Both cards end within 0.12 GiB of their memory; nothing stalled. Receipts:
`benchmarks/mistral5-nano/sglang-262k-quality/`.

**Mistral 5 Nano: a BF16 matmul on gfx1201 is a matrix-instruction sum; a bit-equal read kernel (#82).** rocBLAS
runs the wide-residual read (a batched BF16 matmul with three addends) on the 16x16x16 matrix instruction. Its sum
is not an FP32 sum in any order: exact products, aligned to 2^-24 of the largest operand-exponent sum, cut toward
minus infinity, summed, rounded to FP32 and then BF16 (all 98 elements of 8.4e8 where it differs from the FP32
sum, and 3.2e8 near-cancelling elements). The instruction is not symmetric in k: products in slots 2r and 2r+1 are
added before the cut. The matmul pairs streams 1 and 2; of the 3,360 placements of three streams into the 16 slots
32 equal it on a family built to show the pairing (a large product on a BF16 rounding tie beside two small ones of
opposite sign). The read kernel uses `tl.dot` with the streams in slots 1 to 3 and a second launch for the norm (a
store followed by a load in one Triton program races across warps): 0 of 316 million test elements differ, 136 us
against 1,690 at 1,024 rows. This replaces the FP32-accumulator read of the entry above as the default. Receipts:
`benchmarks/mistral5-nano/kernel-tests/read-matmul/`.

**Mistral 5 Nano: the BF16 vision tower reads as well as the FP32 one; image input beside MTP (#82).** On the
served model both towers pass the five content probes and read all 392 strings of 16 fine-detail pages (codes and
table cells at 10 to 18 px); verbatim both score 212 because the model writes codes of 14 px and above with spaces
around the hyphen and spends its output budget on the format. The FP32 tower costs 8.9 s per screenshot against
0.33 s: FP32 GEMMs are 36 to 43 times slower than BF16 ones on this card (no matrix instruction for FP32). With the
tower streamed from host memory, image requests work beside MTP at 3 draft steps (content probes pass, 4.3 s for a
1,432-token screenshot request). The checkpoint has no video input; the capability validator passed a hallucinated
answer on a substring and now matches whole words and needs the object named. Receipts:
`benchmarks/mistral5-nano/sglang-vision-fp32-ab/`, `benchmarks/mistral5-nano/sglang-image-stream/`.

**Mistral 5 Nano: the allocator filled the cards at depth; a persistent score buffer returns 1.2 GiB (#82).**
`expandable_segments` is not supported by the ROCm build of PyTorch, although the launch environment of every
preset sets it. The prefill index-score buffer grew with the context, the allocator took a new device block every
few chunks and cached every outgrown one: reserved memory rose from 128 MiB to 1.7 GiB above allocated between 32K
and 65K while the live tensors peaked 130 MiB above idle, and the device went to 12 MiB free. That is the stall at
the memory ceiling and the out-of-memory error of the MTP quality gate at 164K. With one persistent buffer per
device a 197K-token prefill ends at 31,390 / 31,161 MiB instead of 32,415 / 32,490 (no MTP, 270K pool) and the MTP
configuration keeps 422 MiB free at 146K instead of 2, at unchanged prefill speed. Receipts:
`benchmarks/mistral5-nano/sglang-memory-trace/`, `benchmarks/mistral5-nano/sglang-score-scratch-ab/`,
`benchmarks/mistral5-nano/sglang-262k-quality-mtp3/`.

**Mistral 5 Nano: image input beside the 262K pool (#82).** Without MTP, FP8 KV, memory fraction 0.95, the tower
streamed from host memory and the persistent score buffer: content probes pass, and a screenshot question that also
needs a password planted in a long log text is answered at 61K, 124K, 197K and 249K prompt tokens (screenshot after
the text) and at 197K with the screenshot first. A card keeps at least 1,084 MiB free through 230K of context.
Receipts: `benchmarks/mistral5-nano/sglang-262k-images/`.

**Mistral 5 Nano: MTP passes the quality gate to 164K (#82).** 3 draft steps, decode and verify graphs, FP8 KV,
memory fraction 0.955 (183,104-token pool), persistent score buffer: needles at 32K, 131K and 164K found 9 of 9,
cold prefill 1,955 / 1,923 / 1,805 tok/s at 7K / 58K / 146K, no re-read on a 107K prefix (appended, branched and
repeated turns), cards at 32,199 / 31,966 of 32,624 MiB afterwards with no out-of-memory error. Before the score
buffer the same gate ran out of memory at 164K. Receipts:
`benchmarks/mistral5-nano/sglang-quality-mtp3-score-buffer/`.

**Mistral 5 Nano: the matrix-instruction read serves the same tokens as the PyTorch read, with decode +6 % and
cold prefill +43 to +46 % (#82).** The wide-residual read computed with `tl.dot` on the 16x16x16 matrix instruction
(streams in k slots 1 to 3, the norm in a second launch) was bit-equal to the BF16 matmul in the kernel test; served,
it is too: tokens, logprobs and top-5 identical over 24 positions of a 28-token prompt and 12 positions of a
3,029-token prompt, three greedy texts the same. Arms in both orders against the PyTorch read (no MTP, FP8 KV, 270K
pool): decode 44.4 / 44.3 against 41.8 / 42.2 tok/s at 27 input tokens and 44.2 / 44.2 against 41.5 / 41.8 at 29K;
cold prefill 2,890 / 2,889 against 1,974 / 1,973 tok/s at 58K and 2,694 / 2,708 against 1,883 / 1,897 at 117K; the
same VRAM afterwards. The FP32-accumulator read is up to 2 % (decode) and 4 % (prefill) faster again and stays off:
its logprobs differ from the first position by up to 0.075 and two of three greedy texts change. The first A/B could
not boot its matrix arm: the read's startup check drew from a host generator while the loader held the card as the
default device (a path the kernel test and the unit tests never run); the check now names the host for every draw and
`check_startup_gpu.py` runs it the way the server does. Receipts: `benchmarks/mistral5-nano/sglang-matrix-read-ab/`.

**SGLang v1.0.1: upstream's decode split loop halves the stage-1 grid on gfx1201; one block per split restores
v1.0.0 (series patch 005).** v1.0.1's grouped Triton decode attention caps stage 1 at
max(32, cores / (requests x head tiles)) programs per request and head tile once the split budget exceeds 32, and
walks the remaining splits inside each program. The R9700 reports 32 cores and this stack runs a 64-split budget, so
a single-request step launched half the blocks it did on v1.0.0. One attention call on an fp8 pool at one request,
the two grids interleaved in one process: the loop takes 1.1-1.3x as long at 29K tokens and 1.2-1.6x at 197K for a
rank with one or two head tiles (North-Mini, Flint, Qwen3.6 27B and MoE, Nemotron-Omni shapes), the same time with
four, and the outputs are bit-equal; one block per split reads v1.0.0's times from 29K up. Serving, three arms in
both orders per preset (v1.0.0, v1.0.1 with the loop, v1.0.1 with one block per split), decode tok/s at a short
prompt / 29K / 59K / 176K input tokens: North-Mini 87.2 / 78.7 / 76.6 / 67.5, 86.7 / 77.6 / 74.2 / 62.6 and 87.0 / 79.0 / 76.8 /
67.4; Nemotron-Omni 94.8 / 91.8 / 90.2 / 85.7, 94.5 / 90.5 / 88.4 / 81.1 and 94.6 / 91.8 / 90.1 / 85.4; Gemma 4 12B
67.0 / 60.8 / 59.8 / 54.4, 66.8 / 59.9 / 57.6 / 49.3 and 66.9 / 61.6 / 60.0 / 54.3 (its server launches grids of one
and of four head tiles; one v1.0.0 run at 29K stalled, and the token gap there is 16.2-16.3 ms on both v1.0.0 boots
against 16.7 with the loop). The loop costs 1.3-2.9 % at 29K (Gemma by token gap), 2.0-3.6 % at 59K and 5.3-9.4 % at
176K, and the greedy text is the same on every arm at every depth. The series keeps one block per split on gfx12
(`SGLANG_RDNA4_DECODE_SPLIT_LOOP=1` restores the loop) and the server logs the stage-1 grid it launched. The
installed series with no switch set reads 87.0 / 79.3 / 76.9 / 67.7 tok/s on North-Mini against v1.0.0's 87.0 /
79.1 / 76.9 / 67.4 (both orders, same text). At 2, 4 and 8 requests per step the loop is never more than 3 % faster
and is up to 1.23x slower, so the default holds at every batch size. A 29K row on single boots had read the loss
as 1-3 %; a rebase gate needs the 176K row in both orders. Split budgets on the same kernel at one request: 128
splits take 0.81-0.88x the time of 64 at 197K on a one-tile rank (Nemotron-Omni, Qwen3.6 MoE) but 1.06-1.07x at
29K and 1.19-1.29x at 4K, and 0.98-1.11x from 29K up on a two-tile rank; 256 is slower than 128 from 29K up and 32
is 1.1-1.55x slower than 64 from 65K up. The budget stays 64. Receipts: `benchmarks/rebase-v101/decode-split-grid/`, bench
`scripts/bench/decode_split_loop_bench.py`.

**Mistral 5 Nano: the 262K gates pass with the matrix-instruction read on (#82).** No MTP, FP8 KV, memory fraction
0.95, 270,336-token pool, streamed tower: needles at 32K, 131K and 229K found 9 of 9; cold prefill 2,962 / 2,871 /
2,515 tok/s at 7K / 58K / 197K against 2,008 / 1,974 / 1,799 on the PyTorch read; decode 44.5 / 44.0 / 43.4 tok/s at
27 / 29K / 117K tokens; no re-read on a 107K prefix (appended, branched and repeated turns); the screenshot question
inside a long log text answered at 61K, 124K, 197K and 249K prompt tokens and at 197K with the screenshot first. One
of eight sampled content probes misses one item (13 slanted lines counted for 12; the same item was missed once in
six runs before the read). Device memory free at 230K of context is 1,072 and 108 MiB, as on the PyTorch read.
Receipts: `benchmarks/mistral5-nano/sglang-262k-read-on/`.

**Mistral 5 Nano: a host-resident embedding table hangs the second card in serving; negative, cause open (#82).**
The token embedding table (262,144 x 3,072 BF16, 0.75 GiB a rank) kept in pinned host memory and read by the card in
place would free the room an MTP draft needs for a 270K pool. One process per card it works: lookups of 1 to 1,024
rows equal the host rows on both cards under the serving environment, at 11 us for 1 row against 10 from device
memory and 445 against 31 for 1,024. In a TP=2 server every boot stalls both ranks at the loader's first device read
of the table with the cards idle, and ends 30 to 40 s later in a failed queue eviction and a reset of the second
card: five of five boots, ten resets, all recovered. The control arms on the device table pass and match the
reference token for token. Two explanations are ruled out. The ROCm runtime's host memory is shared memory on huge
pages under a KFD userptr object, which the kernel may migrate (one forced invalidation evicts the process's queues
for 9 to 14 ms), but with `HSA_USERPTR_FOR_PAGED_MEM=0` the table is an unmovable GTT mapping, the eviction sampler
reads zero until the stall, and the boot fails the same way. The device that owns the pinned pages is the rank's
own card. The option stays off and out of the served tree; the alternative is a host-side gather with an ordinary
copy of the rows. Receipts: `benchmarks/mistral5-nano/sglang-host-embedding/`, test
`experiments/21-mistral5-nano/host_table_backing_gpu.py`.

**SGLang v1.0.1, Qwen4: the upstream prefill hyperconnection mix costs 10 % of cold prefill on gfx1201.** Without
the draft, v1.0.1 read 4.86-4.88 s on a cold 29,264-token prefill against 4.41-4.43 on v1.0.0 and 10.0 s against
9.1 at 58K. The kernel-family profile of both trees names it: v1.0.1 runs `_hc_mix_up_kernel` (1.30 of 9.37 GPU-s
at 29K) where v1.0.0 runs a GEMM plus one elementwise kernel (0.56 GPU-s). It is an upstream path tuned on gfx950
with no switch. Behind a switch, one mechanism per arm: off 4.42-4.43 s at 29K and 9.10 at 58K (two boots, equal to
v1.0.0), on 4.88 and 10.01. The same upstream change fuses the combine with the next norm for decode-sized row
counts, and that one is a gain here (65.7 tok/s against 64.6 at 34 input tokens, 63.8 against 62.9 at 175K), so
it stays on. Decode on v1.0.1 is still 4 % under v1.0.0 (65.7 against 68.6 tok/s) with the cause open. Two
dead ends on the way: upstream's in-place split-K sparse decode is faster than this stack's packed one on v1.0.1
(65.6 against 63.4 tok/s), and upstream's kernels carry the names of ours in the same file, so ours crashed once
reached until renamed. Receipts: `benchmarks/rebase-v101/qwen4-hyperconnection/`.

**Mistral 5 Nano: MTP runs beside images on a 155K pool (#82).** Bounding the vision tower's attention and FFN
transients to 64 MB each (from 256 MB and unbounded) makes room for an image request beside the 3-step draft at memory
fraction 0.955. The preset mode `NANO_MTP=1` as shipped: 154,816-token pool, decode 64.7 / 67.3 / 74.6 / 76.9 tok/s at
27 / 29K / 117K / 146K input tokens (the no-MTP preset reads 44.5 / 44.1 / 43.5 to 117K), cold prefill 2,848 / 2,600
tok/s at 29K / 117K, capabilities 4 of 5 (no video input in the checkpoint). A sibling boot with a 161K pool answered a
screenshot question inside a long log at 30K, 61K, 103K, 129K and 155K prompt tokens; device memory free fell to 20 MiB
on one card in its deepest prefill, without an error. The decode rows use repetitive filler text, which drafts well.
SGLang refuses `min_p` with a draft and the card's default sampling carries `min_p` 0.005, so the mode serves the
OpenAI defaults (temperature 1.0, top_p 1.0); before that change every request that named no `min_p` was answered with
HTTP 400. Receipts: `benchmarks/mistral5-nano/mtp-images/`.

**Mistral 5 Nano: the peer-to-peer all-reduce adds 3 to 4 % of decode, bit-identical (#82).**
`SGLANG_USE_1STAGE_ALLREDUCE=1` moves the 102 reductions of a forward pass off RCCL: 46.1 and 45.8 tok/s against 44.3
and 44.7 at 27 input tokens, 45.7 against 44.2 at 29K, arms in both orders. Tokens, logprobs and top-5 are identical
over 36 probed positions; prefill and memory do not change. The first preset edit had no effect (44.65 tok/s as
shipped): the launcher passes `--disable-custom-all-reduce` unless a preset clears `CUSTOM_AR`, and the A/B did not
go through the launcher. The preset now clears it. Receipts:
`benchmarks/mistral5-nano/onestage-allreduce/`.

**SGLang v1.0.1, Qwen4: the decode gap is an FP4 round trip that runs as PyTorch launches off gfx950.** An eager launch
census of one decode step counts 1,717 launches on v1.0.1 against 1,416 on v1.0.0. The new ones are an upstream FP4
round trip of K and V in every sparse-attention layer (it arrived with the `fp4_e4m3_block16` KV cache and applies to
the other KV dtypes too): one fused Triton kernel on gfx950, a chain of about 25 PyTorch launches a call elsewhere. It
also changes Qwen4's numerics against v1.0.0. Receipts: `benchmarks/rebase-v101/qwen4-decode-census/`.

**SGLang v1.0.1, Qwen4: with the fused FP4 round trip, decode is 6 to 7 % above v1.0.0.** Upstream's fused K/V kernel
runs on gfx1201 once it rounds with `nearbyint` (Triton 3.6's HIP library has no `rint`): bit-equal to the PyTorch
chain on both cards over 240 cases (1 to 4,096 rows, five value ranges), 16 us a call against 75. No draft, both
orders: 72.8 / 72.8 tok/s at 34 input tokens and 70.6 / 70.8 at 175K, against 65.9 / 64.0 on the PyTorch chain and
68.7 / 66.2 on v1.0.0. With MTP 101 to 108 tok/s to 175K. Cold prefill equals v1.0.0 (4.40 s at 29K). This closes
both Qwen4 regressions of the v1.0.1 series. The round trip changes K and V against v1.0.0, so the SWE-bench cell
measured there does not carry over. Receipts: `benchmarks/rebase-v101/qwen4-fused-kv-fp4/`, check
`scripts/bench/qwen4_kv_fp4_round_trip_check.py`.

**Mistral 5 Nano, `NANO_MTP=1`: quality gate (#82).** Needles at 32K, 98K and 147K found 9 of 9; no re-read on an 89K
prefix (appended, branched and repeated turns); four 146K cold prefills at 2,527 tok/s between image probes, without
an error. Peak device memory in use 32,091 of 32,624 MiB. The screenshot at 150K was refused, being larger than the
154,816-token pool. Receipts: `benchmarks/mistral5-nano/mtp-images/driver-gate.log`.

**Mistral 5 Nano: the one-launch MoE router kernel adds 3 % of decode, bit-identical (#82).** 46.1 / 46.4 tok/s
against 44.8 / 44.7 at 27 input tokens, 45.8 / 45.8 against 44.3 / 43.6 at 29K, arms in both orders; ids and scores
equal the stable sort, and tokens, logprobs and top-5 are identical over 36 probed positions. On in the `nano`
preset. Not yet measured together with the peer-to-peer all-reduce. Receipts:
`benchmarks/mistral5-nano/router-kernel/`.

**SGLang v1.0.1, Qwen4 from the installed tree.** Preset as shipped with MTP: decode 104.4 / 106.9 / 103.9 / 98.6 tok/s
at 34 / 7K / 58K / 197K input tokens (v1.0.0 row: 101.7 short, 93.6 at 197K), cold prefill 6,283 / 5,999 / 5,867 tok/s
at 29K / 117K / 197K, needles 9 of 9 to 197K, capabilities 5 of 5. The first appended turn after a 29K prefix is read
again in full, on v1.0.0 as well (4.7 s there). Receipts: `benchmarks/rebase-v101/qwen4-installed/`.

**Mistral 5 Nano: the `nano` preset at 47.9 tok/s, and `NANO_MTP=1` through a memory soak (#82).** With the
peer-to-peer all-reduce and the router kernel both active as shipped: 47.9 / 47.4 / 47.4 / 46.7 / 45.9 tok/s at 27 /
7K / 29K / 117K / 197K input tokens (44.5 to 42.9 before), cold prefill 2,993 / 2,741 tok/s at 29K / 117K. With MTP
beside images 67.8 / 70.8 / 70.5 / 78.4 tok/s at 27 / 7K / 29K / 117K. Six rounds of a screenshot question at 147K
prompt tokens, image probes and a 146K text prefill in the MTP mode: every answer right, no error, device memory in use
flat at 32,072 of 32,624 MiB from round 4. The MTP pool differs from boot to boot (143,040 to 161,152 tokens over five
boots, smallest with both kernels on), so plan for about 140K of context there. Receipts:
`benchmarks/mistral5-nano/preset-row/`, `benchmarks/mistral5-nano/mtp-images/`.

**Mistral 5 Nano: the decode-shaped expert kernel adds 4.5 % and passes its gate; the `nano` preset reads 50.0 tok/s
(#82).** One route per program row in place of the tiled GEMM for batches of up to 4 tokens
(`SGLANG_MISTRAL5_EXPERT_GEMV_ROWS=4`): 46.9 / 46.8 tok/s against 44.8 / 44.8 at 27 input tokens and 46.3 / 45.9
against 44.0 / 44.3 at 29K, both orders; with MTP 0.6 % at 27 and 1.9 % at 29K, one pair. It adds the same products in
another order, so logprobs move by up to 0.02 and greedy text can differ. On the preset as shipped: needles 9 of 9 to
229K, a screenshot question answered at 103K and 204K prompt tokens, capabilities 4 of 4 in three passes, decode 50.0 /
49.6 / 49.5 / 48.7 / 48.0 tok/s at 27 / 7K / 29K / 117K / 197K, cold prefill 2,990 / 2,741 tok/s at 29K / 117K. On in
the preset. The same probes with the tiled GEMM on the same preset give the same verdicts and 47.9 / 45.8 tok/s at 27 /
197K. Receipts: `benchmarks/mistral5-nano/expert-gemv/`.

**Mistral 5 Nano: the ROCm tile of the FP8 sparse-attention kernels holds in serving (#82).** 32-key tile and one stage
against upstream's tile, on an earlier build of the port, both orders: cold prefill 1,741 / 1,679 tok/s against 1,518 /
1,474 at 58K / 117K, decode 38.2 / 37.8 against 37.8 / 36.8 at 27 / 29K. Already in the port. Receipts:
`benchmarks/mistral5-nano/fp8-tile/`.

**Mistral 5 Nano: a larger prefill chunk and the Triton linear-attention kernels both speed it up (#82).**
One boot per arm at memory fraction 0.93, before the all-reduce, router and expert kernels: cold prefill 2,463 / 2,896 /
3,091 / 3,135 tok/s at 58K for chunks of 512 / 1,024 / 2,048 / 4,096, with equal decode and the same three greedy
replies; device memory in use after the runs grows by 224 MiB at 2,048 and 632 MiB at 4,096.
`SGLANG_GDP_ROCM_KERNELS=triton` at the default chunk reads decode 47.4 / 47.0 tok/s against 44.8 / 44.3 at 27 / 29K and
prefill 3,224 / 3,000 against 2,896 / 2,715 at 58K / 117K, and changes one of the three greedy replies. The gate below
adopts both. Receipts: `benchmarks/mistral5-nano/prefill-chunk/`.

**Mistral 5 Nano: the Triton linear-attention kernels and a 2,048-token prefill chunk pass their gate and are in the
`nano` preset, 53.8 tok/s (#82).** Four arms on the preset as shipped, one boot each:

| Linear attention | Chunk | Decode at 27 / 29K / 197K | Cold prefill at 29K / 117K / 197K | Peak device memory, MiB |
|---|---:|---:|---:|---:|
| FLA | 1,024 | 50.0 / 49.5 / 47.8 | 2,993 / 2,742 / 2,545 | 31,698 |
| FLA | 2,048 | 50.0 / 49.5 / 47.7 | 3,194 / 2,914 / 2,683 | 31,763 |
| Triton | 1,024 | 53.6 / 52.8 / 50.9 | 3,348 / 3,035 / 2,793 | 31,697 |
| Triton | 2,048 | 53.7 / 53.0 / 50.8 | 3,655 / 3,290 / 2,989 | 31,767 |

Every arm: capabilities 4 of 4 in three passes, needles 9 of 9 to 229K, a screenshot question right at 103K, 204K and
238K prompt tokens, no re-reads on an 89K prefix, no fault. Greedy text differs between all four arms, so neither
setting is bit-identical. The canonical sweep on the preset reads 53.8 / 53.3 / 53.1 / 52.2 / 51.3 tok/s at 27 / 7K /
29K / 117K / 197K. `NANO_MTP=1` keeps the earlier chunk and kernels, where neither is measured. Receipts:
`benchmarks/mistral5-nano/chunk-gdp-gate/`.

**Mistral 5 Nano: a request with several images no longer ends the server (#82).** An agent that compacts its history
into page images sent five in one request; the server ran out of memory allocating 5.5 GiB and exited. Every earlier
image test had one image per request. Three causes, all fixed:

- The tower encoded all images of a request as one sequence behind a block mask over every patch, which grows with the
  square of the image count. Images are now encoded one at a time.
- The tower's attention and FFN buffers were bounded to 64 MB each only with `NANO_MTP=1`. Unbounded, 1,540 px pages
  left one card about 110 MiB, and a 12-image request then hung it (one reset, recovered). The bound is now the default
  of the preset, and the tower's cached memory is released after each image.
- Encoded images were cached as one tensor per request, dropped above 100 MB (six 1,456 px pages), so every prefill
  chunk encoded all images again: 24 s per 2,048 tokens with 12 pages. Images are now cached one by one.

On the preset, codes planted one per page all read back in order: 5 pages in 17.5 s, 12 in 39.4 s, 20 pages of 1,540 px
(61,639 prompt tokens) in 86.6 s, 5 pages after a long text (174,336 prompt tokens) in 74.9 s. Lowest free memory 713 MiB,
no fault; a screenshot question at 204K and the capability probes pass. Encoding costs about 2 to 3 s per full page. Receipts:
`benchmarks/mistral5-nano/multi-image/`, probe `experiments/21-mistral5-nano/multi_image_probe.py`.

**Mistral 5 Nano misreads exact strings in small page text (#82).** Five 1,456 px pages, one planted code each, two
seeds, greedy: 20 px text reads 5 of 5 every time, 14 px 9 of 10, 11 px 8 of 10, 9 px 0 of 10; the misses are single
wrong characters. Text compaction is the safer choice for an agent whose history holds paths, hashes or numbers.
Receipts: `benchmarks/mistral5-nano/multi-image/dense-*.json`.
