# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on SGLang, two R9700 (#82)

Serves coherent text and images at TP=2 on gfx1201 with a 262K context and a decode graph; greedy output is
repeatable. The launcher preset `nano` is this configuration without MTP (53.8 tok/s at 27 input tokens, 51.3 at
197K; [receipts](../../benchmarks/mistral5-nano/chunk-gdp-gate/)). `NANO_MTP=1` adds MTP beside images on a pool of 143K
tokens or more (67.8 tok/s at 27 input tokens, 78.4 at 117K;
[receipts](../../benchmarks/mistral5-nano/mtp-images/)); the pool size varies from boot to boot.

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
| `0010-rdna4-matrix-read-score-buffer-memory-trace.patch` | The wide-residual read on the matrix instruction (`tl.dot`, streams in k slots 1 to 3, enabled by a startup check; `SGLANG_SHORTCUT_FUSED_READ_FP32` keeps the FP32 kernel), one persistent index-score buffer per device for prefill (`SGLANG_MISTRAL5_SCORE_SCRATCH`), the memory trace (`SGLANG_RDNA4_MEM_TRACE`). |
| `0011-rdna4-read-startup-check-on-the-host.patch` | The read's startup check draws its random streams and builds its constants on the host: under the loader's device context the first version raised on its host generator and no server with the read on could start. |
| `check_startup_gpu.py`, `job-sglang-matrix-read-ab.sh` | The startup check run under the loader's device context and default dtype on one card; the serving A/B of the read (identity probes, then speed arms in both orders). |
| `dump_read_matmul_gpu.py`, `fit_read_matmul.py`, `test_read_dot_gpu.py`, `debug_read_dot_gpu.py`, `tie_family_gpu.py`, `test_matrix_read_gpu.py` | The read's arithmetic: dump of the elements where the matmul differs from an FP32 sum, the offline fit, `tl.dot` layouts against the matmul, the rounding-tie family over every slot placement, the production kernel's test. |
| `prof_vision_fp32_gpu.py`, `rescore_ocr_probe.py`, `deep_image_probe.py` | BF16 against FP32 primitives and tower on one card; whitespace-insensitive rescoring of the fine-detail pages; a screenshot question beside a long log text with a planted fact. |
| `test_index_score.py`, `test_index_select.py` | Both kernels against PyTorch references at 32K / 131K / 262K score widths. |
| `test_shortcut_fused_gpu.py`, `test_shortcut_router_gpu.py`, `test_expert_gemv_gpu.py` | One-card tests of the fused block kernels, the router kernel and the decode-shaped expert kernel against their PyTorch chains (bit equality where it holds, an error bound where the order of a sum differs), with time per call. |
| `test_vision_stream_gpu.py`, `vision_bf16_cpu_trace.py`, `vision_fp32_compute_cpu_check.py` | The vision tower: streamed against resident, BF16 and FP32 on the GPU against FP32 on the CPU; the per-layer BF16 against FP32 trace on the CPU; the FP32-compute option against the FP32 tower. |
| `multi_image_probe.py` | Several page images in one request, each with a planted code, as an agent sends after compacting its history into images. |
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
kernel for the whole boot timeout) until `scripts/gpu_recover.sh` reset it.

**MTP is usable to 164K** (3 draft steps, decode and verify graphs, FP8 KV, memory fraction 0.955, 183,104-token
pool, persistent score buffer; [receipts](../../benchmarks/mistral5-nano/sglang-quality-mtp3-score-buffer/)): a
needle at 10 %, 50 % and 90 % of a 32K, 131K and 164K prompt is found 9 times of 9; cold prefill is 1,955 / 1,923 /
1,805 tok/s at 7K / 58K / 146K; on a 107K prefix the later turns re-read nothing (0 of 4 for an appended turn, a
branched turn and a repeat; first token after 0.11-0.41 s); basic, tool call and thinking pass. The cards end at
32,199 and 31,966 of 32,624 MiB with no fault and no out-of-memory error; a card has 348 MiB free at 131K. The same
gate before the score buffer ran out of memory at 164K.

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

Image input works with the vision tower streamed from host memory per request (nothing resident; bit-equal to the
resident tower on one card, about 0.2 s per request,
[test log](../../benchmarks/mistral5-nano/kernel-tests/vision-tower-gpu.txt)). Beside MTP at 3 draft steps (FP8 KV,
mem fraction 0.93, 66,880-token pool) every content probe passes
([receipts](../../benchmarks/mistral5-nano/sglang-image-stream/)): 3 purple circles and 2 orange squares; the code
word, heading and 12 slanted lines of a 1024x768 card and of a 1080p card; all 8 fields of a rendered settings
dialog (window title, red banner text, region, replica count, the checked box, both buttons and their colors); two
images in one request. A 1,432-token screenshot request with 186 output tokens takes 4.3 s, and decode beside it is
59.4 tok/s at 27 and 65.0 at 29K input tokens. The cards peak at 32,263 of 32,624 MiB during the two-image request,
about 0.9 GiB above idle: images need that much room below the pool. The tower split across the ranks and the
whole tower on each rank read the same (one count of 13 for 12 lines in the second). The checkpoint has no video
input: a video request is answered from nothing ("a woman and a man dance together in a ballroom"), which the
capability validator passed on the substring "ball" and now fails.

**Images work beside the 262K pool** (no MTP, FP8 KV, mem fraction 0.95, 270,336-token pool, streamed tower,
persistent score buffer; [receipts](../../benchmarks/mistral5-nano/sglang-262k-images/)). The content probes pass,
and so does a screenshot question inside a long request: a log text with a planted password, the settings-dialog
screenshot, and a question that needs the password, the region value and the banner text. All three are answered at
61K, 124K, 197K and 249K prompt tokens with the screenshot after the text, and at 197K with the screenshot before
it. The image probes pass again afterwards; a card keeps at least 1,084 MiB free through 230K of context, with no
allocator retry and no fault.

The resident tower (split across the ranks, 98,368-token pool) passes the same probes
([receipts](../../benchmarks/mistral5-nano/sglang-image/)), but each image left more memory in the allocator's
cache and the two-image request stalled at 32,512 of 32,624 MiB on the second card: the rank spins inside `hipFree`
while PyTorch's out-of-memory recovery releases cached blocks (`stall-stack.txt`), the other rank waits for it, and
the scheduler watchdog ends the server after 300 s. One process filling one card to 88 MiB free gets an ordinary
`OutOfMemoryError` instead, so the hang needs the serving setup.

**The BF16 tower is the tower of record.** It is not the FP32 tower: on two probe images 43 of 374 and 213 of 1,260
output tokens have a cosine below 0.98 to the FP32 features, on a CPU as on the cards
([per-layer traces](../../benchmarks/mistral5-nano/kernel-tests/vision-tower-dtype/)); token norms reach 1e3 from
layer 19 and 1e5 in the last layer, and an FP32 residual stream with BF16 branches does not recover it. The served
model reads the same with either ([receipts](../../benchmarks/mistral5-nano/sglang-vision-fp32-ab/)): the five
content probes pass with both, and on 16 pages of random codes and table cells at 10 to 18 px (392 strings, light
and dark) both read every string. Verbatim in the answer both score 212: at 14 px and above the model writes the
codes with spaces around the hyphen ("NH98 - ML 88") and deliberates about the format until the 700-token budget
ends, with every character right in its reasoning. `SGLANG_MISTRAL5_VISION_FP32=1` (FP32 from the BF16 weights) costs
8.9 s per 1280x800 screenshot against 0.33 s: an FP32 GEMM is 36 to 43 times slower than a BF16 one on this card,
which has a matrix instruction for BF16 and none for FP32
([profile](../../benchmarks/mistral5-nano/kernel-tests/vision-tower-dtype/gpu-fp32-profile.txt)).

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
([receipts](../../benchmarks/mistral5-nano/sglang-fused-ops/identity/)).

**The read runs on the card's matrix instruction, and so does its kernel.** The read is a batched BF16 matmul with
three addends; rocBLAS computes it with the 16x16x16 matrix instruction, whose sum is not a sequence of FP32 adds
([dump, fit and tests](../../benchmarks/mistral5-nano/kernel-tests/read-matmul/)):

- The products are exact, aligned to 2^-24 of the largest operand-exponent sum, cut toward minus infinity, summed,
  and the sum is rounded to FP32 and then to BF16. This reproduces all 98 elements of 8.4e8 where the matmul
  differs from the FP32 stream-order sum, and 3.2e8 elements whose first two products nearly cancel (an FP32 sum
  differs on 0.33 % of those). An FP32 batched matmul does equal the FP32 sum.
- The instruction is not symmetric in k: the products in slots 2r and 2r+1 are added before the cut, the others
  are cut on their own. It shows when a large product lies on a BF16 rounding tie beside two small ones of opposite
  sign, 1 element of 3.2e8 near-cancelling ones. A family built on purpose (1.9 million such elements) separates
  the 3,360 placements of three streams into the 16 slots: the matmul pairs streams 1 and 2, and the 32 placements
  with streams 1 and 2 in one pair and stream 0 in the other pair of the same four slots equal it everywhere.
- A kernel with an FP32 accumulator is therefore not bit-equal (served logprobs move by up to 0.075 at the first
  position and two of three greedy texts change), and a store followed by a load of the same memory inside one
  Triton program races across warps (1.1 million wrong elements), so a read and its norm cannot share a launch
  that way.

The read kernel computes the three-term sum with `tl.dot` on the same instruction, streams in slots 1 to 3, and the
norm stays a second launch: 0 of 316 million test elements differ from the matmul at 1 to 1,024 rows (slots 0 to 2
differ on 1.4 million of the tie family), at 28 us against 45 at one row and 136 against 1,690 at 1,024 rows with
the norm. The server enables it only when a startup check on random, near-cancelling and tie streams is bit-equal.

**Served, the matrix read is the PyTorch read, 6 % faster in decode and 43 to 46 % faster in cold prefill.** Against
the PyTorch read on one tree (stable router, fused write, ReLU2 and epilogue in every arm, no MTP, FP8 KV, 270K
pool): tokens, logprobs and top-5 are identical over 24 positions of a 28-token prompt and 12 positions of a
3,029-token prompt, and three greedy texts are the same. The FP32 read differs from the first position (logprobs
by up to 0.075) and changes two of the three texts. Speed, arms in both orders
([receipts](../../benchmarks/mistral5-nano/sglang-matrix-read-ab/)):

| Read | Decode at 27 tokens | Decode at 29K | Cold prefill at 58K | Cold prefill at 117K | VRAM after |
|---|---:|---:|---:|---:|---:|
| PyTorch (matmul) | 41.8 / 42.2 tok/s | 41.5 / 41.8 | 1,974 / 1,973 tok/s | 1,883 / 1,897 | 31,378 / 31,149 MiB |
| Matrix instruction | 44.4 / 44.3 | 44.2 / 44.2 | 2,890 / 2,889 | 2,694 / 2,708 | 31,378 / 31,149 MiB |
| FP32 accumulator (not bit-equal) | 45.2 | 44.5 | 2,997 | 2,810 | 31,393 / 31,164 MiB |

The startup check runs while the loader holds the model's device as the default device, so its host generator and
host constants name the host explicitly (patch 0011; `check_startup_gpu.py` runs the check the way the server
does).

**The gates pass with the matrix read on** (no MTP, FP8 KV, memory fraction 0.95, 270,336-token pool, streamed
tower; [receipts](../../benchmarks/mistral5-nano/sglang-262k-read-on/)). Needles at 10 %, 50 % and 90 % of a 32K,
131K and 229K prompt: 9 of 9. Cold prefill 2,962 / 2,871 / 2,515 tok/s at 7K / 58K / 197K (2,008 / 1,974 / 1,799 on
the PyTorch read). Decode 44.5 / 44.0 / 43.4 tok/s at 27 / 29K / 117K tokens. On a 107K prefix an appended turn, a
branched turn and a repeat re-read nothing (0 of 4 each, first token after 0.09-0.29 s). The screenshot question
inside a long log text is answered at 61K, 124K, 197K and 249K prompt tokens with the screenshot after the text and
at 197K with it first, and the image probes pass again afterwards. Of the eight content probes one misses one item:
the 1920x1080 probe counts 13 slanted lines for 12. That request is sampled, and the same item was missed once in
six runs before the read. Device memory free at 230K of context is 1,072 and 108 MiB (1,084 and 120 on the PyTorch
read), with no allocator retry, fault or out-of-memory error.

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

**The allocator, not the model, filled the cards at depth.** A memory trace (`SGLANG_RDNA4_MEM_TRACE=1`,
[receipts](../../benchmarks/mistral5-nano/sglang-memory-trace/)) shows the live tensors of a deep prefill peaking
130 MiB above their idle level while PyTorch's reserved memory grows from 128 MiB to 1.7 GiB above allocated between
32K and 65K of context, and the device goes from 1.6 GiB free to 12 MiB. Each prefill chunk allocated an index-score
buffer a little larger than the last (the page table grows a page per 64 tokens); the allocator took a new device
block every few chunks (28 between 32K and 65K) and kept every outgrown one cached. `expandable_segments`, which the
launch environment sets, is not supported by the ROCm build of PyTorch, so free blocks of different device
allocations never merge. From there every new size is an out-of-memory retry: the stall inside `hipFree` at the
ceiling, and with MTP an out-of-memory error at 164K in the quality gate
([receipts](../../benchmarks/mistral5-nano/sglang-262k-quality-mtp3/)). One persistent 64 MiB score buffer per
device (`SGLANG_MISTRAL5_SCORE_SCRATCH`, default on) removes it
([A/B on one tree](../../benchmarks/mistral5-nano/sglang-score-scratch-ab/); the MTP control row is the trace job
on the tree before the change); a card has 32,624 MiB:

| Configuration | Score buffer | Cards after the prefill | Free on a card at depth | Cold prefill |
|---|---|---:|---:|---:|
| No MTP, mem fraction 0.95, 270K pool, 197K tokens | per chunk | 32,415 / 32,490 MiB | 12 MiB | 1,780 tok/s |
| the same | persistent | 31,390 / 31,161 MiB | 1,164 MiB | 1,797 tok/s |
| MTP 3 steps, mem fraction 0.955, 183K pool, 146K tokens | per chunk | 32,400 / 32,122 MiB | 2 MiB | 1,782 tok/s |
| the same (117K, then 146K tokens) | persistent | 32,113 / 31,884 MiB | 422 MiB | 1,838 / 1,807 tok/s |

## Open

- A server started text-only answers an image request with a made-up description instead of an error.
- Images beside MTP at depth: the MTP configuration keeps 0.4 GiB free and an image request needs about 0.9.
- MTP beside a 262K pool needs about 0.8 GiB more per card (candidates: the embedding table on the host, FP8 KV for
  the MTP layer).
- MTP against no MTP: which stage of the verify pass differs from the single-row decode pass (logprobs differ by up
  to 0.035 from the second token).
- The other MoE routers of the tree that select with `torch.topk(sorted=False)` (`layers/moe/topk.py`): whether
  the presets that use them repeat.
- The MTP quality gate on the matrix-instruction read.
- Prefill: 2,690-2,890 tok/s cold with the matrix-instruction read; serving A/Bs of the FP8 sparse attention tile
  and the chunk size.
- Serving A/Bs of the router kernel, the decode-shaped expert kernel and the one-stage all-reduce.
- Convert to numbered patches when v1.0.1 is promoted.
