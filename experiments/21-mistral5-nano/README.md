# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on SGLang, two R9700 (#82)

Work in progress: serves coherent text at TP=2 on gfx1201 with a 262K context, decode graphs and MTP, and reads
images on the cards at a reduced pool; greedy output is repeatable. Not a preset and not a README row yet (the
quality gate at depth, a safe memory configuration and image input beside the full pool are open).

## What is here

| File | Content |
|---|---|
| `0001-upstream-mistral-large-5-gfx950-enablement-on-v1.0.1.patch` | The upstream SGLang `mistral_large_5` model and its AMD gfx950 enablement (open upstream pull requests, Apache-2.0), applied on our v1.0.1 patch series; five hunks resolved by hand, the bare-tekken Pixtral processor fallback is not applied. |
| `0002-rdna4-gfx1201-paths.patch` | Our gfx1201 delta: packed MXFP4 W4A16 Triton expert kernel (`kernels/ops/moe/mistral5_mxfp4_emul.py`), a PyTorch index scorer where upstream calls AITER, the trunk served from the BF16 weights the checkpoint stores, the gfx950-only gates relaxed, `SGLANG_MISTRAL5_TEXT_ONLY=1`. |
| `0003-rdna4-triton-index-score-select-decode-graph.patch` | Triton index scorer (`mistral5_index_score.py`: FP8 keys read in place through the page table, hardware FP8 cast, one launch per layer) and a two-pass radix top-k select (`mistral5_index_select.py`) in place of the PyTorch scorer and `torch.topk`; a fixed score width so decode captures into a graph; the eager-only and BF16-KV-only gates limited to gfx950. |
| `0004-rdna4-mtp-gdp-triton-verify-graphs.patch` | MTP on gfx1201: the upstream fused Triton GDP kernels (open upstream pull request, Apache-2.0) with verify routed to them on ROCm, the MTP gate limited to gfx950, the draft's expert runner pinned to Triton, the sparse-attention page table widened by the speculative tail, the target embedding adopted before the KV pool is sized, and `SGLANG_GDP_ROCM_KERNELS` (FLA default, fused Triton for an A/B). |
| `0005-rdna4-image-input-vision-tower-split.patch` | Image input: the bare-tekken Pixtral processor, the vision tower split across the two TP ranks, Pixtral attention in query chunks. |
| `0006-rdna4-sparse-mqa-fp8-hardware-cast-tile.patch` | FP8 rows of the sparse attention kernel: the hardware E4M3 cast on gfx120x and the tile options of the BF16 kernels. |
| `0007-rdna4-vision-stream-pixtral-slices.patch` | `SGLANG_MISTRAL5_VISION_STREAM` (the tower stays in host memory and is copied one unit at a time per image), the Pixtral rotary step in patch slices, no all-zero block mask for a single image. |
| `0008-rdna4-stable-router-fused-block-kernels-trace.patch` | The stable-sort MoE router on ROCm (`SGLANG_SHORTCUT_STABLE_ROUTER_TIES`), the per-stage checksum trace (`SGLANG_SHORTCUT_TRACE`), one-launch kernels for the wide-residual read+norm, write, clamped ReLU2 and expert activation (`SGLANG_SHORTCUT_FUSED_BLOCK_OPS`, `SGLANG_SHORTCUT_FUSED_READ`), an opt-in per-process memory cap (`SGLANG_RDNA4_DEVICE_MEMORY_RESERVE_MIB`). |
| `0009-rdna4-router-kernel-expert-decode-kernel-vision-fp32.patch` | One-launch MoE router kernel (`kernels/ops/moe/shortcut_router.py`, `SGLANG_SHORTCUT_ROUTER_KERNEL`), the decode-shaped expert kernel (`SGLANG_MISTRAL5_EXPERT_GEMV_ROWS`, opt-in), the vision tower computed in FP32 from BF16 weights (`SGLANG_MISTRAL5_VISION_FP32`, opt-in), the read audit (`SGLANG_SHORTCUT_READ_AUDIT`). |
| `test_index_score.py`, `test_index_select.py` | Both kernels against PyTorch references at 32K / 131K / 262K score widths. |
| `test_shortcut_fused_gpu.py`, `test_shortcut_router_gpu.py`, `test_expert_gemv_gpu.py` | One-card tests of the fused block kernels, the router kernel and the decode-shaped expert kernel against their PyTorch chains (bit equality where it holds, an error bound where the order of a sum differs), with time per call. |
| `test_vision_stream_gpu.py`, `vision_bf16_cpu_trace.py`, `vision_fp32_compute_cpu_check.py` | The vision tower: streamed against resident, BF16 and FP32 on the GPU against FP32 on the CPU; the per-layer BF16 against FP32 trace on the CPU; the FP32-compute option against the FP32 tower. |
| `make_ocr_probes.py`, `score_ocr_probe.py` | Fine-detail image probes of random content (code grids at 10-18 px, service tables) and their scorer. |
| `test_expert_kernel.py` | Expert kernel against a dequantized PyTorch reference at the per-rank shapes (512 experts, 768 → 2048 → 768, top 10). |
| `launch-32k.args`, `job-sglang-32k.sh` | Launch flags and the measurement job at 32K. |
| `launch-262k-template.args`, `job-sglang-262k-arms.sh` | The 262K launch template and the eager / graph / FP8-KV arms job. |
| `prof_req.py`, `prof_parse.py` | Server profiler request and trace summary helpers. |
| `job-sglang-mtp-bringup.sh`, `job-sglang-mtp-262k.sh` | MTP jobs: kernel tests + eager and graph arms; MTP at the 262K pool with a no-MTP control. |
| `greedy_repeat_probe.py`, `logprob_repeat_probe.py` | Repeat greedy requests on one server with logprobs: text hashes over three prompts, and per-position logprob spread (position 0 isolates the prefill). |
| `trace_diff.py`, `arm_compare.py` | First stage of the forward pass that differs between identical requests (from the checksum trace); token-by-token comparison of two serving arms. |
| `job-sglang-stable-router-repeat.sh` | The repeatability job: stable router, `torch.topk` control, eager trace, MTP. |
| `step_census.py` | Per-step kernel census of a profiler trace (launch counts and times between two marker kernels). |
| `job-vllm-baseline.sh` | The vLLM ROCm branch baseline on the same cards (comparison input only). |

Base: SGLang v1.0.1 with the 13-patch squashed series (not promoted to `patches/` yet), env with Triton 3.6,
PyTorch 2.11 + ROCm 7.2. Receipts: [benchmarks/mistral5-nano](../../benchmarks/mistral5-nano/).

## Measured (TP=2, no MTP, text-only, single stream)

262K context, 270,336-token pool, one running request, 24 recurrent-state slots (patches 0001-0003):

| Arm | 27 tokens | 29K | 117K | 205K | Cold prefill at 58K | VRAM per card |
|---|---:|---:|---:|---:|---:|---:|
| Eager, BF16 KV | 18.6 tok/s | 18.5 | 13.9 | 13.5 | 1,762 tok/s | 31.7-32.4 GiB |
| Decode graph, BF16 KV | 38.0 | 37.1 | 37.5 | 36.9 | 1,769 | 31.8-32.4 GiB |
| Decode graph, FP8 KV | 37.5 | 36.3 | 36.3 | 35.7 | 1,521 | 30.9-31.7 GiB |

**262K is usable without MTP** (decode graph, FP8 KV, memory fraction 0.95, stable router, fused write, ReLU2 and
expert epilogue; [receipts](../../benchmarks/mistral5-nano/sglang-262k-quality/)): a needle at 10 %, 50 % and 90 %
of a 32K, 131K and 229K prompt is found 9 times of 9; cold prefill is 2,008 / 1,974 / 1,799 tok/s at 7K / 58K /
197K; on a 107K prefix the later turns re-read nothing (0 of 4 for an appended turn, a branched turn and a repeat;
first token after 0.09-0.32 s); basic, tool call and thinking pass. The cards end at 32,605 and 32,509 of 32,624
MiB with no fault, stall or out-of-memory error in the log: the configuration runs at the device ceiling.

MTP (patch 0004), decode graph for verify and draft, FP8 KV, the same input sizes:

| Arm | 27 tokens | 29K | 117K | 205K | Tokens per verify | Pool |
|---|---:|---:|---:|---:|---:|---:|
| MTP 3 steps, eager | 31.7 tok/s | 40.6 | - | - | 1.9-2.6 | 63,424 |
| MTP 3 steps, graphs | 49.5 | 60.3 | - | - | 2.0-2.5 | 63,424 |
| MTP 2 steps, graphs | 54.6 | 60.0 | - | - | 1.9-2.2 | 63,424 |
| MTP 3 steps, graphs, pool fix | 49.2 | 56.9 | 58.2 | 57.5 | 1.9-2.6 | 244,096 |

A verify cycle is 40-41 ms at 3 steps and 35-36 ms at 2 (26.5 ms per token without MTP). The 63K pool of the first
three rows came from the draft's placeholder embedding (0.75 GiB) being allocated when the pool was sized; with the
target embedding adopted first and mem fraction 0.965 the pool is 244,096 tokens with 0.88 GiB free after capture.
The fused Triton GDP kernel tests pass on one card (prefill, decode, decode graph bit-exact, verify).

**Mem fraction 0.965 with MTP has no margin and is not a serving setting.** At 117K input and deeper the second
card ends within 0.1 GiB of its memory in both runs (32,505 and 32,537 of 32,624 MiB). The run above finished; the
repeat ([receipts](../../benchmarks/mistral5-nano/sglang-env-ab/)) measured 50.7 / 63.2 tok/s at 27 / 29K and 58.9 on
the first 117K request, then both ranks stalled in the second one: no kernel message, no out-of-memory error, the
scheduler watchdog after 300 s. The second card stayed unusable for user space (the next boot hung in its first
kernel for the whole boot timeout) until `scripts/gpu_recover.sh` reset it. The MTP rows at depth are to be
re-measured at a lower memory fraction.

The standard launch environment of `scripts/common.sh` changes nothing measurable on this model (decode graph, FP8
KV, three boots): 37.8 / 36.8 and 37.7 / 36.7 tok/s at 27 / 29K against 37.3 / 36.8 without it, cold prefill 1,517 /
1,516 / 1,516 tok/s at 58K. The rows above ran without it.

The three greedy chat probes are correct in every arm and byte-identical between the eager and graph BF16 arms.

**Greedy output is repeatable once the MoE router sorts its experts with a stable sort.** Before the fix six
flushed repeats of three prompts gave 1 to 6 distinct outputs of 6 in every configuration (eager and graph, BF16
and FP8 KV, custom all-reduce and RCCL, with and without MTP), and runs with the same text differed by 0.06-0.11
in token logprob ([receipts](../../benchmarks/mistral5-nano/sglang-greedy-repeat/)). A bit checksum of every stage
of the forward pass (`SGLANG_SHORTCUT_TRACE`, eager) put the first difference between identical requests at the
first MoE layer: the router logits are bit-identical and the selected experts are the same set in another order
([bisect](../../benchmarks/mistral5-nano/sglang-greedy-repeat/bisect/)). `torch.topk(sorted=False)` on gfx1201
returns its selection in an order that changes between identical calls; the order is the order of the FP32 sum
over the ten expert outputs, a BF16 rounding flips, and 44 layers amplify it to 0.5 on runner-up logits. Upstream
sorts with a stable argsort on gfx950 only, and only on the logit-space route; Nano routes in score space (a first
version of the switch that covered the logit-space route changed nothing). With the stable sort on both routes
(`SGLANG_SHORTCUT_STABLE_ROUTER_TIES`, default on for ROCm,
[receipts](../../benchmarks/mistral5-nano/sglang-greedy-repeat/stable-router/)):

| Arm | 28-token prompt, 8 runs x 24 positions | 3,029-token prompt, 6 runs x 12 positions | Three prompts, distinct outputs of 6 |
|---|---|---|---|
| stable sort, graph | logprob spread 0.0 | 0.0 | 1 / 1 / 1 |
| `torch.topk`, graph (control, same tree) | 0.051 | 0.267 | 2 / 4 / 5 |
| stable sort, eager with the trace (4 runs x 8 positions) | 0.0, every stage identical | 0.0, every stage identical | not run |
| stable sort, MTP at 3 draft steps, graph | 0.0 | 0.0 | 1 / 1 / 1 |

The stable sort costs about 1 % of decode and nothing at prefill (decode graph, FP8 KV, two boots per side in
both orders, [receipt](../../benchmarks/mistral5-nano/sglang-greedy-repeat/stable-router/speed-ab-driver.log)):
38.17 / 38.04 tok/s with `torch.topk` against 37.37 / 37.72 at 27 input tokens, 37.81 / 37.77 against 37.46 / 37.42
at 29K, cold prefill at 58K 1,741 / 1,732 against 1,740 / 1,742 tok/s.

The eager and the graph server give the same tokens, logprobs and top-5 at every compared position. The MTP
server does not match the server without MTP: the first token (prefill only) is identical, from the second on the
logprobs differ by up to 0.035 and the texts diverge, so the verify pass (several rows per step) is not
numerically the single-row decode pass.
After the pool and graph capture a card has 0.97 GiB free with BF16 KV and 1.93 GiB with FP8 KV.

32K context, before the Triton index path (patches 0001-0002), with the vLLM baseline on the same cards:

| Engine | 27 tokens | 7.3K | 22K | VRAM per card |
|---|---:|---:|---:|---:|
| SGLang, eager, PyTorch scorer | 19.1 tok/s | 15.2 | 15.0 | 31.6-32.3 GiB |
| vLLM ROCm branch, no MTP | 27.7 | 27.6 | 27.8 | 30.8 GiB |
| vLLM ROCm branch, MTP depth 3 | 39.5 (unverified, empty sample) | 55.1 | 53.0 | 32.1 GiB |

With the PyTorch scorer and a 154K pool the same server measured 14.4 / 13.6 tok/s at 58K / 117K and a cold prefill
of 1,095 tok/s at 58K; at a 270K pool it ran out of memory inside the scorer during a 117K prefill.

Index kernels on one card: scorer 0.02-0.04 ms per decode row against 1.7-3.6 ms in PyTorch, 0.3-0.4 ms per
prefill sub-chunk against 10-35 ms; select 0.09 ms per row at any width, the same set as `torch.topk`.

SGLang: weight load 41-61 s (27.3 GiB per card, experts stay packed at 22.3 GiB per rank), boot 77-96 s. Expert
kernel: bit-exact at 1 token, within one BF16 step at 4 and 33, 0.136 ms per single-token call. Capabilities at
32K: basic, tool call and thinking pass; vision and video fail because the tower is not loaded.

## Images

With the vision tower split across the two ranks and resident on the cards (FP8 KV, mem fraction 0.95, 98,368-token
pool) every content probe passes ([receipts](../../benchmarks/mistral5-nano/sglang-image/)): 3 purple circles and
2 orange squares; the code word, heading and 12 slanted lines of a 1024x768 card and of a 1080p card; all 8 fields
of a rendered settings dialog (window title, red banner text, region, replica count, the checked box, both buttons
and their colors). A 1,432-token screenshot request with 211 output tokens takes 7.2 s. Each image left more
memory in the allocator's cache (31,773 to 32,404 MiB over five images), and the two-image request stalled at
32,512 of 32,624 MiB on the second card: the rank spins inside `hipFree` while PyTorch's out-of-memory recovery releases cached blocks
(`stall-stack.txt`), the other rank waits for it, and the scheduler watchdog ends the server after 300 s. This is
the same stall as the MTP run at mem fraction 0.965. One process filling one card to 88 MiB free gets an ordinary
`OutOfMemoryError` instead, so the hang needs the serving setup; a per-process cap below the device ceiling
(`SGLANG_RDNA4_DEVICE_MEMORY_RESERVE_MIB`) is written and not yet shown to prevent it. The tower streamed from host
memory per request (nothing resident) is the path for images beside the full pool; it is bit-equal to the resident
tower on one card and adds about 0.2 s per request
([test log](../../benchmarks/mistral5-nano/kernel-tests/vision-tower-gpu.txt)). In BF16 the masked and the unmasked attention call of
the tower differ from each other as much as each differs from the FP32 tower; in FP32 they agree (cosine 0.999997).

The tower computed in BF16 is not the tower computed in FP32: on the two probe images 43 of 374 and 213 of 1,260
output tokens have a cosine below 0.98 to the FP32 features (minimum 0.28 and 0.02), on a CPU as on the cards
([per-layer traces](../../benchmarks/mistral5-nano/kernel-tests/vision-tower-dtype/)). The FP32 tower on the GPU
matches the FP32 tower on the CPU (cosine at least 0.99999), so this is BF16 arithmetic and not a GPU operator:
token norms reach 1e3 from layer 19 and 1e5 in the last layer. `SGLANG_MISTRAL5_VISION_FP32=1` computes the tower in
FP32 from the BF16 weights (cast per unit; bit-equal to the FP32 tower rounded to BF16) at 9.2 s per 1280x800
screenshot against 0.42 s in BF16 on one card. An FP32 residual stream with BF16 branches does not recover it (26 of
374 tokens still below 0.98). Whether the model reads fine detail better with the FP32 tower is not measured yet;
the content probes above ran with the BF16 tower.

## Where the time goes

Server profiler, eager, FP8 KV, per rank ([receipts](../../benchmarks/mistral5-nano/sglang-profile/)):

| | Launches per rank | Traced GPU time | Largest items |
|---|---:|---:|---|
| Decode step, 27 tokens | 3,341 | 44.0 ms | cross-card reduction 102 x 0.19 ms (includes waiting for the peer), GDP input projection 36 x 0.13 ms, expert GEMM 56 x 0.04-0.06 ms, output head 1.4 ms, about 2,800 elementwise launches of 1-2 us |
| Decode step, 117K | 3,350 | 66.7 ms | the same, plus index scoring and selection over the context |
| Prefill chunk of 1,024 at 117K | 5,222 | 620 ms | wide-residual reads 101 x 1.6 ms (a batched BF16 matmul of 1,024 one-row products), expert GEMM 56 x 1.6 ms, cross-card reduction 102 x 0.73 ms, GDP state update 48 x 1.4 ms, index select 120 x 0.42 ms and score 60 x 0.37 ms, elementwise about 80 ms |

One MoE layer is 91 launches at decode. The block's small chains (a wide-residual read is 3 launches plus the norm,
100 per step; a write is 10, 72 per step; the clamped ReLU2 7; the expert activation 9) each have a one-launch
Triton kernel ([test log](../../benchmarks/mistral5-nano/kernel-tests/fused-block-kernels.txt)): at 1,024 rows the
read with its norm takes 18.6 us against 1,680, the write 30.8 against 187, the ReLU2 13.7 against 81, and the
activation as the expert GEMM's epilogue takes a 1,024-token expert call from 4.9 to 2.8 ms. Write, ReLU2 and the
epilogue are bit-equal to their PyTorch chains (ReLU2 on all 65,536 BF16 inputs) and the served output with them is
identical token by token, logprobs included
([receipts](../../benchmarks/mistral5-nano/sglang-fused-ops/identity/)). The read is not bit-equal to the BLAS matmul
it replaces: over 70 million test elements the kernel returns the exact sum of the three products rounded once on
every element, the matmul differs from that on 22. With the fused read the served logprobs move by up to 0.075 at
the first position and two of three greedy texts change; each configuration repeats bit for bit. Its speed in
serving is not measured yet.

The MoE route (sigmoid, bias, stable sort, gather, renormalization: 46 us eager at one row) has a kernel that
selects by ten leftmost-argmax passes and renormalizes in the order of PyTorch's GPU sum, found by test (one
accumulator per position modulo 8, then neighbours): the same ids and weight bits on every test case, 21 us at one
row, 30 against 110 at 1,024 rows
([log](../../benchmarks/mistral5-nano/kernel-tests/router-kernel.txt)). A decode-shaped expert kernel (one route per
program row; the tiled GEMM computes 15 padded rows per expert at one token) takes an expert call from 125 to
75-91 us at one token and from 326 to 216 at four; it sums in another order and stays within 2e-4 of the output
row's RMS of the tiled kernel
([log](../../benchmarks/mistral5-nano/kernel-tests/expert-decode-kernel.txt)). Neither is measured in serving yet.
Kernel benches on one card
([receipts](../../benchmarks/mistral5-nano/kernel-tests/)): the expert kernel routes 10.2 TFLOP/s at 1,024 tokens
(6.3 ms per call) against 109 TFLOP/s for a dense BF16 GEMM of the
same work; the FP8-KV sparse attention kernel costs 14.8 ms per 1,024 rows against 2.7 ms for BF16 KV, and a 32-row
tile brings it to 2.8-3.0 ms (not yet measured in serving).

## Memory

The checkpoint is 58.9 GiB: routed experts 44.6 (MXFP4, split per rank), trunk 6.3, embedding + head 3.0,
vision 3.1, MTP 1.75. With the vision tower loaded a card has 0.84 GiB left after weights and the state cache
does not fit; text-only leaves 4.2 GiB. KV is one head: about 7.6 KB per token in BF16 across the 8 attention
layers, so 262K tokens is about 2 GiB per card. The recurrent state is 13.5 MB per slot: the default 88 slots take
1.17 GiB, 24 slots 0.33 GiB, which is what lets a 270K-token pool fit.

## Open

- Quality gate at depth with MTP; a memory margin below the device ceiling for the 262K configuration.
- A memory configuration with margin: MTP at a smaller pool, no MTP at the 270K pool, and whether the per-process
  cap prevents the stall at the ceiling.
- MTP against no MTP: which stage of the verify pass differs from the single-row decode pass (logprobs differ by up
  to 0.035 from the second token).
- The other MoE routers of the tree that select with `torch.topk(sorted=False)` (`layers/moe/topk.py`): whether
  the presets that use them repeat.
- Prefill: 1,520-1,770 tok/s cold; fused block kernels, the FP8 sparse attention tile and the chunk size.
- Images beside the full pool (streamed tower); whether the FP32 tower reads fine detail better than the BF16
  tower on the served model, and why FP32 is 20 times slower than BF16 on the card.
- Serving A/Bs of the fused read, the router kernel, the decode-shaped expert kernel and the one-stage all-reduce.
- Vision (needs about 3 GiB per card back: FP8 KV, fewer state slots, the tower split across the ranks).
- Convert to numbered patches when v1.0.1 is promoted.
