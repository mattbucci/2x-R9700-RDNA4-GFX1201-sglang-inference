# Operational rules

These rules apply to automation and model work in this repository.

## Serving environment

- Engine: SGLang only.
- Default source: `/data/sgl-v100` (SGLang v1.0.0, peeled tag commit `168f85b3a`, plus the 128-patch series).
- Default conda environment: `sglang-triton36-v100`.
- Kernel source for the native HIP builds: `/data/sgl-v100/python/sglang/kernels/aot`.
- The version-pinned values above live in `scripts/common.sh`; when the stack is promoted, that file and this list move together. Older trees (`/data/sgl-v0518`, `/data/sgl-v0516`, ...) are retained untouched as rollbacks, never edited.
- GPUs: 2× Radeon AI PRO R9700, gfx1201, 32 GiB each.
- ROCm: 7.2 (HIP 7.2.26015), PyTorch 2.11.0+rocm7.2, Triton 3.6.0, transformers 5.12.1.
- AITER is unsupported on gfx1201 and must remain disabled.

Use `scripts/common.sh` to activate the environment and install the standard RDNA4 runtime variables.

## Host requirements

TP=2 requires:

- `CONFIG_HSA_AMD_P2P=y`
- `CONFIG_PCI_P2PDMA=y`
- `iommu=pt` in the kernel command line

Verify before diagnosing collective performance:

```bash
zcat /proc/config.gz | grep -E 'CONFIG_HSA_AMD_P2P|CONFIG_PCI_P2PDMA'
grep -o 'iommu=pt' /proc/cmdline
```

The host also boots with `amdgpu.runpm=0` (no BACO runtime suspend of the cards) and `kernel.yama.ptrace_scope=0` (the SGLang watchdog's
py-spy rank stacks). Check `/sys/module/amdgpu/parameters/runpm` = 0 and
`/proc/sys/kernel/yama/ptrace_scope` = 0 after any kernel or bootloader change; the kernel command
line lives in `/etc/kernel/cmdline` (dracut `kernel-install`) and the existing systemd-boot entries
under `/efi/loader/entries/`.

The root ports of this board expose no PCIe error reporting (no AER capability), so the kernel log and the
`aer_dev_*` counters stay at zero. Read the cards' own status registers instead:
`sudo python3 scripts/pcie_link_errors.py scan` after any hardware change or card fault, `rate` for errors per
second under load. `sudo scripts/install_link_loggers.sh` starts three loggers at boot (`gpu_telemetry.sh`,
`watch`, `speed --log`), so a card loss has a sensor and link history; do not start a second error logger by
hand, two of them clear each other's status bits. An idle card parks its link at 2.5 GT/s and raises it to 16 GT/s
whenever it is touched, so an idle rig retrains about once a second and link errors only show at 16 GT/s: under
load, or in the short windows after a sensor read. The second card's link through the slot splitter logs bad
packets on one lane, from tens to thousands per second, more when the card is cold
(`benchmarks/validation/pcie-link-errors-2026-12-06.json`); that card is the only one that has dropped off the bus.
A loss is dated by the kernel line `snd_hda_intel <audio function>: Unable to change power state from D3hot to
D0, device inaccessible`, which appears within a second of it; the server is killed by its own timeouts
ten minutes later, so a watchdog kill is a consequence, not a cause.

SWE-bench Lite cells run on one scaffold, oh-my-pi (`SCAFFOLDS=omp`, the `run_model_cycle.sh` default). The seven-scaffold
Qwen3.8 v5 matrix put six scaffolds within four points of each other, so a second scaffold is a hosting-error investigation
to be named explicitly, never a default cost of scoring a model. Every lane keeps the same 29-minute wall and output cap.

`systemd-tmpfiles-clean.timer` ages `/tmp` entries out after 10 days whether or not a process holds
them open, and the bake-off queue keeps its flock on `/tmp/swebench-bakeoff.lock` for a multi-week
cycle. `/etc/tmpfiles.d/swebench-bakeoff.conf` (source: `systemd/tmpfiles-swebench-bakeoff.conf`)
excludes the lock, the score-phase lock dir and the scratchpads; after a host
rebuild confirm it with `systemd-tmpfiles --cat-config | grep swebench-bakeoff`. Never park new
long-lived pid or lock files under `/tmp` without adding them there.

On Arch Linux, use current `pkgctl` tooling rather than retired `asp` workflows. Do not replace distro ROCm or RCCL packages casually; this repository assumes the system ROCm layout under `/opt/rocm`.

## Safe GPU operation

Before launching a server or benchmark:

```bash
pgrep -af 'calibrat|llmcompressor|oneshot|GPTQModifier|quantize_|run_reap|merge.py'
pgrep -af 'sglang.launch_server|launch_server.py'
```

Never overlap model serving with calibration, pruning, large checkpoint conversion, or another server. These jobs compete for RAM, PCIe bandwidth, and page cache, invalidating measurements and risking OOM termination.

Use the repository watchdog for long-running servers. If one TP rank stalls, capture process stacks before cleanup when possible.

Write multi-day server and job logs under `/data/logs`, never under `/tmp` (a 31 GB tmpfs). Keep `NCCL_DEBUG` at its `WARN` default for anything that runs longer than a boot check: at `INFO`, RCCL logs per collective on graph-free decode paths (~4 GB/h), and a full `/tmp` does not stop dependent jobs — it degrades them silently (agent scaffolds fail with `ENOSPC` and keep emitting empty results). Check `df -h /tmp /data` before and during long unattended runs.

### Wedged card after a GPU hang

A card can come back from a kernel-side reset and still be unusable. Signs:
- The server log ends in `HW Exception by GPU node-N ... reason :GPU Hang`, then `Fatal Python error: Aborted`.
- `dmesg` shows `amdgpu <pci>: GPU reset(N) succeeded!` and `device wedged, but recovered through reset`.
- Every later boot stalls in `init_world_group`; a `py-spy dump` of `sglang::scheduler_TP0` shows it, and the boot sits silent for its whole health timeout.

The known trigger is VRAM exhaustion while Triton kernels are still loading lazily. Look for `device-loaded after serving started` with under 0.5 GiB free.

To recover without a reboot, stop every server and driver by PID (`scripts/free_gpu.sh`), then run
`scripts/gpu_recover.sh <pci-address>`. The script refuses while anything holds `/dev/kfd` or the card's render node. It forces a clean reset through the card's `amdgpu_gpu_recover` debugfs node, then checks both R9700s with a matmul.

Torch also lists the integrated GPU, and touching it dumps core; the script limits itself with `HIP_VISIBLE_DEVICES=0,1`. A card that has fallen off the bus (`ENODEV`, `device lost from bus`) needs a reboot instead.

Drivers that boot a server wait with `wait_server_ready <server log> <server pid>` from `scripts/wait-ready.sh`: three consecutive `/health` 200 answers, a 12-minute deadline (`BOOT_TIMEOUT`), and return code 2 as soon as the log shows `GPU Hang`, `HW Exception` or `Memory access fault`. On 2 the driver stops its sweep; a retry or the next arm on a wedged card only stalls again.

## SGLang changes

- Edit the live tree (`/data/sgl-v100`) only for experiments intended for that stack.
- Retained changes must become atomic numeric patches.
- Replay the full series from the pristine base version (the peeled `v1.0.0` commit) after every patch edit.
- Require strict application, path/mode equivalence, and focused tests.
- Preserve unrelated user changes in both repositories and live source trees.
- Keep opt-out environment switches for risky backend-specific optimizations until their fallback has been validated.

## Quantization pipeline

Use the separate `quant` environment for calibration. A typical build is:

1. Start from the upstream BF16 checkpoint.
2. Apply REAP/REAM only when expert pruning or merging is required.
3. Calibrate with the model’s real capabilities represented.
4. Export compressed-tensors weights.
5. Convert to the native AWQ layout when that is the validated serving path.
6. Merge any preserved BF16 vision or state-space components.
7. Audit weights and scales against the BF16 base.
8. Launch and validate all applicable capabilities.
9. Run long-context coherence and performance checks.

Never publish a third-party quantization as a local ship. Community artifacts may be used as baselines or compatibility probes.

## Calibration coverage

Calibration data must cover every behavior the ship promises:

- code and tool use for coding models;
- reasoning for thinking models;
- image/video/audio for multimodal models;
- representative chat roles and multi-turn tool results.

MoE calibration needs enough samples to activate rare experts. Do not infer expert coverage from aggregate loss alone.

Keep DeltaNet, Mamba/SSM recurrent projections, routers, gates, embeddings, output heads, and fragile multimodal components in their validated dtype unless a dedicated experiment proves safe quantization.

## AWQ integrity

Run:

```bash
python scripts/eval/check_awq_scales.py /path/to/awq --base /path/to/bf16
```

The checker validates scale tensors and packed weights. The base comparison distinguishes structural dead-channel zero scales from zero scales over live weights. An unmapped or shape-mismatched zero remains flagged.

For conversion correctness, compare dequantized weights against the source tensor and investigate any substantial cosine-similarity or magnitude loss.

## Chat and capability validation

For every model:

- confirm the checkpoint supplies the intended chat template;
- confirm special tokens encode as single IDs;
- select the matching reasoning and tool-call parsers;
- test a real structured tool call and a multi-turn tool result;
- use content-specific vision/video/audio probes;
- verify long-context output is coherent, not merely allocatable.

Keyword presence alone is not a multimodal correctness test.

## Benchmark methodology

Single-user decode is the primary metric. Record:

- exact model/checkpoint;
- source commit and patch stack;
- actual input and output token counts;
- TP size, graph state, attention/MoE backend, KV dtype, and memory fraction;
- warm/cold cache state;
- individual runs and the reported statistic;
- output coherence and capability result.

Keep comparison methods identical. Do not compare a server-log throughput number with a streaming-TPOT number as if they were the same metric.

At least one deep-context point must use diverse real content. Repetitive filler can inflate prefix reuse and speculative acceptance.

## Regression policy

A change is retained only when it:

1. passes an isolated correctness check;
2. improves the intended serving metric or capacity;
3. preserves coherent output;
4. survives a reverse or fallback A/B when practical;
5. does not silently broaden risk to unrelated model families.

Document rejected experiments in [benchmarks/FINDINGS.md](benchmarks/FINDINGS.md) as final dispositions, not chronological debugging narratives.
