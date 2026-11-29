#!/bin/bash
# Recover an R9700 that the kernel reset after a GPU hang but that stays wedged for user space.
#
# Symptom chain: a server log ends in "HW Exception by GPU node-N ... reason :GPU Hang" and
# "Fatal Python error: Aborted"; dmesg shows "amdgpu <pci>: GPU reset(N) succeeded!" and "device
# wedged, but recovered through reset"; every later boot stalls in init_world_group (py-spy dump of
# sglang::scheduler_TP0) and a plain matmul on that card never returns. Reading the card's
# amdgpu_gpu_recover debugfs node forces a second, clean reset; no reboot is needed. A card that
# fell off the bus (ENODEV, "device lost from bus") is a different failure: reboot for that.
#
# Usage: scripts/gpu_recover.sh <pci-address, e.g. 0000:03:00.0> [--dry-run]
# Refuses while any process holds /dev/kfd or the card's render node (stop servers first:
# scripts/free_gpu.sh). Needs passwordless sudo for debugfs.
set -u
PCI="${1:?usage: gpu_recover.sh <pci-address> [--dry-run]}"
DRY="${2:-}"
PY="${PY:-$HOME/miniforge3/envs/sglang-triton36-v0523/bin/python}"

node=$(sudo -n sh -c 'for d in /sys/kernel/debug/dri/[0-9]*; do [ -f "$d/name" ] && echo "$d $(cat "$d/name")"; done' \
       | awk -v pci="$PCI" '$0 ~ "dev="pci && $1 !~ /\/1[0-9][0-9]$/ {print $1; exit}')
[ -n "$node" ] || { echo "no amdgpu debugfs node for $PCI" >&2; exit 1; }
render=$(ls -d /sys/bus/pci/devices/$PCI/drm/renderD* 2>/dev/null | head -1 | xargs -r basename)
echo "card $PCI: debugfs $node, render node ${render:-none}"

users=$(sudo -n fuser /dev/kfd ${render:+/dev/dri/$render} 2>/dev/null | tr -s ' ')
if [ -n "${users// /}" ]; then
    echo "refusing: processes hold the card or /dev/kfd:${users}" >&2
    sudo -n fuser -v /dev/kfd ${render:+/dev/dri/$render} >&2
    exit 1
fi
[ "$DRY" = "--dry-run" ] && { echo "dry run: would read $node/amdgpu_gpu_recover"; exit 0; }

echo "recover returned: $(sudo -n cat "$node/amdgpu_gpu_recover")"
sudo -n dmesg -T | grep "amdgpu $PCI" | grep -E "GPU reset|wedged|lost" | tail -2

# The two R9700s only: torch also lists the integrated GPU, and touching it dumps core.
HIP_VISIBLE_DEVICES=0,1 timeout 120 "$PY" -I -c '
import torch, time
for i in range(torch.cuda.device_count()):
    t = time.time(); a = torch.randn(4096, 4096, device=f"cuda:{i}"); (a @ a).sum().item()
    print(f"cuda:{i} {torch.cuda.get_device_name(i)}: matmul ok in {time.time() - t:.2f} s, "
          f"{torch.cuda.mem_get_info(i)[0] / 2**30:.1f} GiB free")
' || { echo "matmul check failed or hung: reboot (see rules-for-agents.md, Safe GPU operation)" >&2; exit 1; }
