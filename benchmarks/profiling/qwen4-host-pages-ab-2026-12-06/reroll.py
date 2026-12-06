"""Force one KFD userptr eviction/restore per SGLang scheduler: MADV_COLLAPSE (via process_madvise) one 2 MiB
virtually aligned block of the PLE host table that is not already a contiguous huge page. Contents are unchanged;
the MMU notifier invalidates the registered range and KFD evicts + restores the process's queues.
usage: reroll.py [blocks=1]   (root)"""
import ctypes
import os
import random
import re
import struct
import sys
import time

TAG = "sglang::" + "scheduler_TP"
SYS_pidfd_open, SYS_process_madvise, MADV_COLLAPSE = 434, 440, 25
libc = ctypes.CDLL(None, use_errno=True)


class iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


def schedulers():
    out = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                c = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")[0].decode(errors="replace")
            except OSError:
                continue
            if c.startswith(TAG):
                out[c[len(TAG):].strip()] = int(p)
    return out


def table_vma(pid):
    best = None
    for line in open(f"/proc/{pid}/maps"):
        m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) rw-p 00000000 00:00 0\s*$", line)
        if m:
            a, b = int(m.group(1), 16), int(m.group(2), 16)
            if b - a >= 8 << 30 and (best is None or b - a > best[1] - best[0]):
                best = (a, b)
    return best


def scattered_block(pid, a, b, tries=200):
    with open(f"/proc/{pid}/pagemap", "rb") as f:
        for _ in range(tries):
            blk = random.randrange((a + (2 << 20) - 1) >> 21, b >> 21)
            va = blk << 21
            f.seek((va >> 12) * 8)
            e = struct.unpack("<512Q", f.read(512 * 8))
            pf = [x & ((1 << 55) - 1) for x in e]
            if not all(x >> 63 & 1 for x in e):
                continue
            if pf[0] % 512 or any(pf[i] != pf[0] + i for i in range(512)):
                return va
    return None


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for rank, pid in sorted(schedulers().items()):
        vma = table_vma(pid)
        if vma is None:
            print(f"tp{rank} no anonymous table mapping (hugetlb table?)"); continue
        a, b = vma
        pidfd = libc.syscall(SYS_pidfd_open, pid, 0)
        if pidfd < 0:
            print(f"tp{rank} pidfd_open failed errno {ctypes.get_errno()}"); continue
        for _ in range(n):
            va = scattered_block(pid, a, b)
            if va is None:
                print(f"tp{rank} no scattered block found"); break
            iov = iovec(va, 2 << 20)
            t0 = time.time()
            r = libc.syscall(SYS_process_madvise, pidfd, ctypes.byref(iov), 1, MADV_COLLAPSE, 0)
            err = ctypes.get_errno() if r < 0 else 0
            ev = sum(int(open(x).read()) for x in __import__("glob").glob(f"/sys/class/kfd/kfd/proc/{pid}/stats_*/evicted_ms"))
            print(f"{time.strftime('%H:%M:%S')} tp{rank} pid {pid} va {va:#x} rc {r} errno {err} {1000*(time.time()-t0):.1f} ms kfd_ev {ev}")
        os.close(pidfd)


if __name__ == "__main__":
    main()
