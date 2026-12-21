# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on SGLang, two R9700 (#82)

Work in progress: serves coherent text at TP=2 on gfx1201; not a preset and not a README row yet.

## What is here

| File | Content |
|---|---|
| `0001-upstream-mistral-large-5-gfx950-enablement-on-v1.0.1.patch` | The upstream SGLang `mistral_large_5` model and its AMD gfx950 enablement (open upstream pull requests, Apache-2.0), applied on our v1.0.1 patch series; five hunks resolved by hand, the bare-tekken Pixtral processor fallback is not applied. |
| `0002-rdna4-gfx1201-paths.patch` | Our gfx1201 delta: packed MXFP4 W4A16 Triton expert kernel (`kernels/ops/moe/mistral5_mxfp4_emul.py`), a PyTorch index scorer where upstream calls AITER, the trunk served from the BF16 weights the checkpoint stores, the gfx950-only gates relaxed, `SGLANG_MISTRAL5_TEXT_ONLY=1`. |
| `test_expert_kernel.py` | Expert kernel against a dequantized PyTorch reference at the per-rank shapes (512 experts, 768 → 2048 → 768, top 10). |
| `launch-32k.args`, `job-sglang-32k.sh` | Launch flags and the measurement job. |
| `job-vllm-baseline.sh` | The vLLM ROCm branch baseline on the same cards (comparison input only). |

Base: SGLang v1.0.1 with the 13-patch squashed series (not promoted to `patches/` yet), env with Triton 3.6,
PyTorch 2.11 + ROCm 7.2. Receipts: [benchmarks/mistral5-nano](../../benchmarks/mistral5-nano/).

## Measured (TP=2, no MTP, eager, BF16 KV, text-only, single stream)

| Engine | 27 tokens | 7.3K | 22K | VRAM per card |
|---|---:|---:|---:|---:|
| SGLang, this port | 19.1 tok/s | 15.2 | 15.0 | 31.6-32.3 GiB |
| vLLM ROCm branch, no MTP | 27.7 | 27.6 | 27.8 | 30.8 GiB |
| vLLM ROCm branch, MTP depth 3 | 39.5 (unverified, empty sample) | 55.1 | 53.0 | 32.1 GiB |

SGLang: weight load 41 s (27.3 GiB per card, experts stay packed at 22.3 GiB per rank), boot 77-86 s, pool
154,240 tokens at 2 running requests. Expert kernel: bit-exact at 1 token, within one BF16 step at 4 and 33,
0.136 ms per single-token call. Capabilities at 32K: basic, tool call and thinking pass; vision and video fail
because the tower is not loaded. Three chat probes correct (42; primes below 60 sum 440; merge function).

## Memory

The checkpoint is 58.9 GiB: routed experts 44.6 (MXFP4, split per rank), trunk 6.3, embedding + head 3.0,
vision 3.1, MTP 1.75. With the vision tower loaded a card has 0.84 GiB left after weights and the state cache
does not fit; text-only leaves 4.2 GiB. KV is one head: about 7.6 KB per token in BF16 across the 8 attention
layers, so 262K tokens is about 2 GiB per card.

## Open

- Decode graphs: the upstream ROCm path is eager only; the index scorer uses data-dependent PyTorch.
- Index scoring kernel (Triton) in place of the PyTorch fallback; decode drops 19.1 → 15.0 with depth.
- MTP (gated off on ROCm upstream); the vLLM branch gains 2x from depth 3.
- FP8 KV; vision (needs about 3 GiB per card back); context to 262K.
- Convert to numbered patches when v1.0.1 is promoted.
