#!/usr/bin/env python3
"""What backs HIP "pinned" host memory on this rig, and does the host-resident embedding table survive it.

In serving, every boot with the host table stalled both ranks at the loader's first device read and ended in a
GPU reset of the second card; the standalone card tests passed. The ROCm runtime allocates host memory for the
cards as shared anonymous memory under a KFD userptr object, which the kernel may migrate: each migration evicts
every queue of the process until the object's pages are validated again (issue #64). HSA_USERPTR_FOR_PAGED_MEM=0
makes the runtime take that memory from GTT instead. One process per run, the card current as in a rank process:

  --device N            the card; the runtime's environment (HSA_*, HIP_*, GPU_*) is printed: run it under the
                        serving environment, the earlier card tests ran without it
  --invalidate K        after the lookups, with the card idle: drop the page-table entries of K 2 MiB pieces of the
                        table (madvise DONTNEED on a shared mapping keeps the data), and report the eviction time
                        KFD charges the process for each and the data afterwards. Skipped unless the mapping is shared.

Prints the mapping behind the table (path, flags, resident and huge-page sizes), the GTT taken per card, lookups
against the host rows, timings against a device table, KFD eviction time before and after, and
`HOST TABLE BACKING PASS|FAIL` (PASS = every lookup equals the host rows and the data survives).
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
import statistics
import sys
import time


def kfd_evicted(pid: int) -> dict:
    out = {}
    for f in sorted(glob.glob(f"/sys/class/kfd/kfd/proc/{pid}/stats_*/evicted_ms")):
        try:
            out[f.split("stats_")[1].split("/")[0]] = int(open(f).read().strip() or 0)
        except (OSError, ValueError):
            pass
    return out


def gtt_used() -> list:
    out = []
    for c in sorted(glob.glob("/sys/class/drm/card[0-9]/device/mem_info_gtt_used")):
        try:
            out.append(int(open(c).read()) >> 20)
        except (OSError, ValueError):
            pass
    return out


def mapping_of(ptr: int) -> dict:
    """The /proc/self/smaps entry that contains `ptr`."""
    entry, inside = {}, False
    with open("/proc/self/smaps") as f:
        for line in f:
            head = line.split(None, 5)
            if "-" in head[0] and len(head) >= 5 and not head[0].endswith(":"):
                if inside:
                    break
                lo, hi = (int(x, 16) for x in head[0].split("-"))
                inside = lo <= ptr < hi
                if inside:
                    entry = {"range_mib": (hi - lo) >> 20, "perms": head[1],
                             "path": head[5].strip() if len(head) > 5 else "(anonymous)"}
            elif inside:
                key, _, value = line.partition(":")
                if key in ("Rss", "AnonHugePages", "ShmemPmdMapped", "FilePmdMapped", "Locked", "VmFlags"):
                    entry[key] = " ".join(value.split())
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--rows", type=int, default=262144)
    ap.add_argument("--width", type=int, default=3072)
    ap.add_argument("--invalidate", type=int, default=0)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F

    from sglang.srt.layers.host_resident_embedding import HostResidentEmbedding

    pid = os.getpid()
    torch.cuda.set_device(a.device)
    device = torch.device(f"cuda:{a.device}")
    torch.zeros(1, device=device)
    print(f"torch {torch.__version__}, devices {torch.cuda.device_count()}, current {torch.cuda.current_device()}, "
          f"HSA_USERPTR_FOR_PAGED_MEM={os.environ.get('HSA_USERPTR_FOR_PAGED_MEM', '(unset)')}", flush=True)
    print("runtime environment: " + " ".join(
        f"{k}={v}" for k, v in sorted(os.environ.items())
        if k.startswith(("HSA_", "HIP_", "GPU_", "PYTORCH_HIP", "CUDA_VISIBLE", "ROC", "NCCL_"))), flush=True)
    g = torch.Generator().manual_seed(7)
    table = torch.empty((a.rows, a.width), dtype=torch.bfloat16)
    for start in range(0, a.rows, 32768):  # no 3 GiB FP32 temporary
        n = min(32768, a.rows - start)
        table[start:start + n] = torch.randn(n, a.width, generator=g).to(torch.bfloat16)
    gtt0, ev0 = gtt_used(), kfd_evicted(pid)
    module = HostResidentEmbedding(a.rows, a.width)
    t0 = time.perf_counter()
    module.load_table(table, device)
    load_s = time.perf_counter() - t0
    host_ptr = module.weight.data_ptr()
    print(f"loaded for {device} in {load_s:.2f} s; GTT used per card {gtt0} -> {gtt_used()} MiB; "
          f"KFD eviction time so far {kfd_evicted(pid)} ms (before the table {ev0})", flush=True)
    m = mapping_of(host_ptr)
    print(f"mapping behind the table: {m}", flush=True)
    resident = table.to(device)
    ok = True
    ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for n in (1, 4, 64, 1024):
        equal, times = True, {"host": [], "device": []}
        for r in range(40):
            ids = torch.randint(0, a.rows, (n,), generator=g).to(device)
            order = (("host", module.weight), ("device", resident))
            for name, weight in order if r % 2 == 0 else order[::-1]:
                ev[0].record()
                out = F.embedding(ids, weight)
                ev[1].record()
                ev[1].synchronize()
                times[name].append(ev[0].elapsed_time(ev[1]) * 1000)
                if name == "host":
                    equal &= torch.equal(out.cpu().view(torch.int16), table[ids.cpu()].view(torch.int16))
        ok &= equal
        print(f"{n} rows: equal to the host's rows {equal}; host table {statistics.median(times['host']):.1f} us, "
              f"device table {statistics.median(times['device']):.1f} us", flush=True)
    print(f"KFD eviction time after the lookups {kfd_evicted(pid)} ms", flush=True)

    if a.invalidate:
        shared = m.get("perms", "").endswith("s")
        if not shared:
            print(f"invalidation skipped: the mapping is not shared ({m.get('perms')}, {m.get('path')})", flush=True)
        else:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            piece = 2 << 20
            first = (host_ptr + piece - 1) // piece * piece
            span = a.rows * a.width * 2
            host = module._host
            for i in range(a.invalidate):
                addr = first + (i * (span // a.invalidate)) // piece * piece
                if addr + piece > host_ptr + span:
                    break
                torch.cuda.synchronize(device)
                before = kfd_evicted(pid)
                t0 = time.perf_counter()
                rc = libc.madvise(ctypes.c_void_p(addr), piece, 4)  # MADV_DONTNEED
                time.sleep(1.5)  # the card stays idle while KFD restores the queues
                after = kfd_evicted(pid)
                row = (addr - host_ptr) // (a.width * 2) + 1
                rows = torch.arange(row, min(row + 64, a.rows))
                kept = torch.equal(host[rows].view(torch.int16), table[rows].view(torch.int16))
                t1 = time.perf_counter()
                out = F.embedding(rows.to(device), module.weight).cpu()
                read_ms = (time.perf_counter() - t1) * 1000
                same = torch.equal(out.view(torch.int16), table[rows].view(torch.int16))
                ok &= kept and same
                print(f"invalidation {i}: madvise rc {rc} at +{(addr - host_ptr) >> 20} MiB; eviction time charged "
                      f"{ {k: after[k] - before.get(k, 0) for k in after} } ms; host rows kept {kept}; "
                      f"device read afterwards equal {same} in {read_ms:.1f} ms", flush=True)
            print(f"mapping after the invalidations: {mapping_of(host_ptr)}", flush=True)
    print(f"HOST TABLE BACKING {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
