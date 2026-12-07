#!/usr/bin/env python3
"""PCIe link error check for the GPU slots. Run as root (extended config space is root-only).

A marginal riser, cable or slot shows up as correctable link errors (bad TLP, bad DLLP, replay timer
timeout, REPLAY_NUM rollover) and per-lane errors in the status registers of the devices on the link.
The kernel only reports them when the root port has Advanced Error Reporting; a root port without it
leaves the kernel log and the `aer_dev_*` sysfs counters at zero while the registers fill up. This tool
reads the registers directly.

    sudo python3 scripts/pcie_link_errors.py scan
        One table row per device on each GPU chain (root port, switch ports, GPU): link speed and
        width, ASPM, whether the device has AER, and the error bits that are set now. Reads only.

    sudo python3 scripts/pcie_link_errors.py rate --seconds 10
        Read-and-clear loop over every device on the chains for N seconds; prints error events per
        second per device. An event is "the status bit was found set", so the number is a lower bound.
        Run it under load and again when idle.

    sudo python3 scripts/pcie_link_errors.py watch --out /data/logs/gpu-telemetry/pcie/link-errors.jsonl
        Logger: every --interval seconds, a --burst second read-and-clear loop per chain; one JSON line
        with the counts ("n" polls in "s" seconds), what was already set when the burst began ("gap":
        set at some point in the "gap_s" seconds since the previous burst, which is the measure for rare
        events), the slot link's speed and width when they change, the GPU's config-space liveness and a
        flag for bridges that lost their bus numbers (a bridge that was reset reads secondary bus 0: that
        separates a link-down reset from a dead GPU). The first time a device stops answering, the config
        space of the whole chain is saved next to the log.

    sudo python3 scripts/pcie_link_errors.py speed --seconds 30
    sudo python3 scripts/pcie_link_errors.py speed --log /data/logs/gpu-telemetry/pcie/link-speed.jsonl
        Link speed changes, read from the root ports only (no traffic on the links). A card that no
        process holds parks its link at 2.5 GT/s and raises it when the card is touched, so a rig
        without a server changes speed about once a second. While a compute process holds the card (a
        loaded server, idle or busy) the link stays at full speed. `--seconds` polls as fast as it can
        and prints the changes with the time the Link Training bit was set for each. `--log` polls
        every --poll-us microseconds and writes one line per minute and port (changes up and down,
        longest training time, `slow_training` = episodes longer than --slow-ms, share of time at full
        speed) plus a line at once for anything unusual: a speed or width that is neither the parked
        nor the full one, the data link going inactive, and the first ten slow episodes of a minute.
        Reads only.

A count is the number of polls that found the bit set, so it saturates at the poll rate. For a rate
estimate use -ln(1 - count/n) * n / s (errors arriving at random between polls).

The status bits are write-one-to-clear. `rate` and `watch` clear them; `scan` does not. When the root
port has AER and the kernel's AER service handles the errors, prefer `dmesg` and the sysfs counters
(`scan` prints them) because the kernel clears the same bits.

At 16 GT/s every lane also carries a data parity check, reported per lane as `parity<N>` (the port's own
receiver found a parity mismatch on lane N), and it exists on ports that have no AER. One read with two
or more lanes set is counted as one `parity_burst` instead. On the AMD root ports measured here a burst
is the trace of one pass through Recovery: 99.6 % of observed Recovery episodes had a burst within 10 us,
and the number of lanes per burst follows a fair coin per lane, so a burst says nothing about a lane or
a direction. `parity_burst` at the root port is therefore the Recovery counter (a link with bit errors
in idle symbols recovers hundreds of times a second without one bad TLP), and only single-lane flags at
the card describe a lane. `training` at a root port counts polls that found the Link Training bit set;
`training / n` is the fraction of time the link spent in Recovery.

A port without AER still has two flags, and both directions of a link can be told apart with them:
`dev_correctable` (Device Status: this port's own receiver saw a correctable error) and, on a port with
a slot, `link_state_changed` (Slot Status: the data link went down or came up). Both are set from boot
until something clears them, so `scan` usually shows them once; `rate` and `watch` clear them first and
then count only new events. A `link_state_changed` that comes back means the link dropped.

Registers: PCI Express capability (0x10) device status +0x0A, link capability +0x0C, link control +0x10,
link status +0x12, slot capabilities +0x14, slot status +0x1A; AER extended capability (0x0001)
uncorrectable status +0x04, correctable status +0x10; Secondary PCI Express extended capability (0x0019)
lane error status +0x08; Physical Layer 16.0 GT/s extended capability (0x0026) local data parity mismatch
status +0x10. Link status bit 11 is Link Training.
"""
import argparse
import json
import os
import struct
import sys
import time

SYS = "/sys/bus/pci/devices"
SPEED = {1: "2.5", 2: "5", 3: "8", 4: "16", 5: "32", 6: "64"}
PORT_TYPE = {0: "endpoint", 1: "legacy endpoint", 4: "root port", 5: "switch upstream", 6: "switch downstream",
             7: "PCIe-to-PCI bridge", 9: "root complex endpoint"}
CE_BITS = {0: "rx_err", 6: "bad_tlp", 7: "bad_dllp", 8: "replay_rollover", 12: "replay_timeout",
           14: "corrected_internal", 15: "header_log_overflow"}  # bit 13 (advisory non-fatal) is ignored
UE_BITS = {4: "data_link_protocol", 5: "surprise_down", 12: "poisoned_tlp", 13: "flow_control", 14: "completion_timeout",
           15: "completer_abort", 16: "unexpected_completion", 17: "receiver_overflow", 18: "malformed_tlp",
           19: "ecrc", 20: "unsupported_request", 21: "acs_violation", 22: "uncorrectable_internal"}
ADVISORY = 1 << 13


class Dev:
    def __init__(self, bdf, write=False):
        self.bdf = bdf
        self.fd = os.open(f"{SYS}/{bdf}/config", os.O_RDWR if write else os.O_RDONLY)
        self.std, self.ext = {}, {}
        if self.rd(0x06, 2) & 0x10:
            ptr, seen = self.rd(0x34, 1) & 0xFC, set()
            while ptr and ptr not in seen:
                seen.add(ptr)
                self.std[self.rd(ptr, 1)] = ptr
                ptr = self.rd(ptr + 1, 1) & 0xFC
        off, seen = 0x100, set()
        while off and off not in seen and off < 0x1000:
            seen.add(off)
            raw = os.pread(self.fd, 4, off)
            if len(raw) < 4:
                break
            head = struct.unpack("<I", raw)[0]
            if head in (0, 0xFFFFFFFF):
                break
            self.ext[head & 0xFFFF] = off
            off = head >> 20
        self.pcie = self.std.get(0x10)
        self.aer = self.ext.get(0x0001)
        self.sec = self.ext.get(0x0019)
        self.phy16 = self.ext.get(0x0026)

    def rd(self, off, n=4):
        raw = os.pread(self.fd, n, off)
        return int.from_bytes(raw, "little") if len(raw) == n else (1 << (8 * n)) - 1

    def wr(self, off, value, n=4):
        os.pwrite(self.fd, value.to_bytes(n, "little"), off)

    def alive(self):
        return self.rd(0, 2) not in (0xFFFF, 0)

    def port_type(self):
        return (self.rd(self.pcie + 2, 2) >> 4) & 0xF if self.pcie else None

    def has_slot(self):
        return bool(self.pcie and self.port_type() in (4, 6) and self.rd(self.pcie + 2, 2) & 0x100)

    def hotplug(self):
        """Hot-plug capable slot: the kernel's hotplug driver owns the slot status bits, leave them alone."""
        return bool(self.has_slot() and self.rd(self.pcie + 0x14) & 0x40)

    def link(self):
        if not self.pcie:
            return {}
        cap, ctl, sta = self.rd(self.pcie + 0x0C), self.rd(self.pcie + 0x10, 2), self.rd(self.pcie + 0x12, 2)
        return {"speed": SPEED.get(sta & 0xF, "?"), "width": (sta >> 4) & 0x3F, "max_speed": SPEED.get(cap & 0xF, "?"),
                "max_width": (cap >> 4) & 0x3F, "aspm": ["off", "L0s", "L1", "L0s+L1"][ctl & 3]}

    def errors(self, clear=False, bursts=False):
        """Names of the error bits that are set; with clear=True they are written back (write-one-to-clear).
        With bursts=True a parity read with several lanes set is one `parity_burst`."""
        out = []
        if self.aer:
            ce = self.rd(self.aer + 0x10)
            if ce != 0xFFFFFFFF:
                ce &= ~ADVISORY
                out += [name for bit, name in CE_BITS.items() if ce >> bit & 1]
                if ce and clear:
                    self.wr(self.aer + 0x10, ce)
                ue = self.rd(self.aer + 0x04)
                out += ["ue_" + name for bit, name in UE_BITS.items() if ue >> bit & 1]
                if ue and clear:
                    self.wr(self.aer + 0x04, ue)
        if self.sec:
            lanes = self.rd(self.sec + 0x08)
            if lanes != 0xFFFFFFFF:
                out += [f"lane{i}" for i in range(32) if lanes >> i & 1]
                if lanes and clear:
                    self.wr(self.sec + 0x08, lanes)
        if self.phy16:
            par = self.rd(self.phy16 + 0x10)
            if par != 0xFFFFFFFF:
                if bursts and par & (par - 1):
                    out.append("parity_burst")
                else:
                    out += [f"parity{i}" for i in range(32) if par >> i & 1]
                if par and clear:
                    self.wr(self.phy16 + 0x10, par)
        if self.pcie and not self.aer:
            sta = self.rd(self.pcie + 0x0A, 2)
            if sta != 0xFFFF:
                bits = sta & 0x7
                out += [name for bit, name in ((0, "dev_correctable"), (1, "dev_nonfatal"), (2, "dev_fatal")) if bits >> bit & 1]
                if bits and clear:
                    self.wr(self.pcie + 0x0A, bits, 2)
        if self.has_slot() and not self.hotplug():
            slot = self.rd(self.pcie + 0x1A, 2)
            if slot != 0xFFFF and slot & 0x100:
                out.append("link_state_changed")
                if clear:
                    self.wr(self.pcie + 0x1A, 0x100, 2)
        return out


def gpu_chains(bdfs=None, include_all=False):
    """[[root port, ..., GPU], ...] for display-class devices behind a root port that has a slot."""
    chains = []
    for name in sorted(os.listdir(SYS)):
        if bdfs:
            if name not in bdfs:
                continue
        else:
            try:
                cls = int(open(f"{SYS}/{name}/class").read(), 16)
            except (OSError, ValueError):
                continue
            if cls >> 16 != 0x03:
                continue
        parts = [p for p in os.path.realpath(f"{SYS}/{name}").split("/") if p.count(":") == 2 and "." in p]
        if not parts:
            continue
        if not bdfs and not include_all:
            try:
                if not Dev(parts[0]).has_slot():
                    continue
            except OSError:
                continue
        chains.append(parts)
    return chains


def sysfs_aer_total(bdf):
    try:
        for line in open(f"{SYS}/{bdf}/aer_dev_correctable"):
            if line.startswith("TOTAL_ERR_COR"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def cmd_scan(args):
    for chain in gpu_chains(args.bdf, args.all):
        print(f"chain {' > '.join(chain)}")
        for bdf in chain:
            try:
                d = Dev(bdf)
            except OSError as exc:
                print(f"  {bdf}  unreadable: {exc}")
                continue
            if not d.alive():
                print(f"  {bdf}  config space reads ffff (device not answering)")
                continue
            ln = d.link()
            errs = d.errors()
            total = sysfs_aer_total(bdf)
            print(f"  {bdf}  {PORT_TYPE.get(d.port_type(), '?'):17s} {ln.get('speed', '?'):>4} GT/s x{ln.get('width', '?'):<2} "
                  f"(max {ln.get('max_speed', '?')} x{ln.get('max_width', '?')})  ASPM {ln.get('aspm', '?'):6s} "
                  f"AER {'yes' if d.aer else 'NO '}  errors now: {', '.join(errs) if errs else 'none'}"
                  + (f"  kernel correctable total: {total}" if total is not None else ""))
        if not Dev(chain[0]).aer:
            print("  note: the root port has no AER capability, so the kernel cannot log errors on this link")
    print("dev_correctable, link_state_changed and parity<N> are set from boot until cleared; `rate` shows whether they come back")


def burst(devs, seconds):
    """Read-and-clear loop. Returns (counts, polls, seconds, pre): `pre` is what one clearing pass found
    before the loop, which is history and not part of the rate."""
    pre = clear_sticky(devs)
    counts = {d.bdf: {} for d in devs}
    roots = [(d, d.pcie + 0x12) for d in devs if d.pcie and d.port_type() == 4]
    polls, t0 = 0, time.perf_counter()
    while True:
        polls += 1
        for d in devs:
            for name in d.errors(clear=True, bursts=True):
                counts[d.bdf][name] = counts[d.bdf].get(name, 0) + 1
        for d, off in roots:
            if d.rd(off, 2) & 0x800:
                counts[d.bdf]["training"] = counts[d.bdf].get("training", 0) + 1
        dt = time.perf_counter() - t0
        if dt >= seconds:
            return counts, polls, dt, pre


def open_chain_devs(chains):
    devs = []
    for chain in chains:
        for bdf in chain:
            try:
                d = Dev(bdf, write=True)
            except OSError:
                continue
            if d.aer or d.sec or d.pcie:
                devs.append(d)
    return devs


def clear_sticky(devs):
    """One clearing pass; returns what was set, so history from before the measurement is not counted as a rate."""
    return {d.bdf: found for d in devs for found in [d.errors(clear=True)] if found}


def cmd_rate(args):
    chains = gpu_chains(args.bdf, args.all)
    devs = open_chain_devs(chains)
    counts, polls, dt, before = burst(devs, args.seconds)
    if before:
        print("set before the measurement (cleared, not counted): " + "; ".join(f"{b} {', '.join(v)}" for b, v in before.items()))
    print(f"{polls} polls of {len(devs)} devices in {dt:.1f} s")
    for chain in chains:
        print(f"chain {' > '.join(chain)}")
        for bdf in chain:
            if bdf in counts:
                c = counts[bdf]
                print(f"  {bdf}  " + (", ".join(f"{k} {v / dt:.1f}/s" for k, v in sorted(c.items())) if c else "no errors"))
    if args.json:
        json.dump({"seconds": round(dt, 2), "polls": polls, "events": counts, "chains": chains}, open(args.json, "w"), indent=1)


def dump_chain(chain, path):
    """Config space of every device on the chain as hex, for a loss that a reboot would erase."""
    snap = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "chain": chain, "config": {}}
    for bdf in chain:
        try:
            fd = os.open(f"{SYS}/{bdf}/config", os.O_RDONLY)
            snap["config"][bdf] = os.pread(fd, 4096, 0).hex()
            os.close(fd)
        except OSError as exc:
            snap["config"][bdf] = f"unreadable: {exc}"
    with open(path, "w") as fh:
        json.dump(snap, fh, indent=1)


def cmd_watch(args):
    chains = gpu_chains(args.bdf, args.all)
    groups = [(chain, open_chain_devs([chain]), Dev(chain[-1]), Dev(chain[0])) for chain in chains]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = open(args.out, "a", buffering=1)
    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "start", "chains": chains,
                          "interval": args.interval, "burst": args.burst,
                          "set_before": clear_sticky([d for _, devs, _, _ in groups for d in devs])}) + "\n")
    last_link, dumped, last_end = {}, set(), {}
    while True:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        for chain, devs, gpu, root in groups:
            rec = {}
            try:
                began = time.perf_counter()
                counts, polls, dt, pre = burst(devs, args.burst)
                rec = {bdf: c for bdf, c in counts.items() if c}
                rec["s"], rec["n"] = round(dt, 3), polls
                if pre and chain[-1] in last_end:
                    rec["gap"], rec["gap_s"] = pre, round(began - last_end[chain[-1]], 2)
                last_end[chain[-1]] = time.perf_counter()
                ln = root.link()
                state = f"{ln.get('speed')}x{ln.get('width')}" + ("+training" if root.pcie and root.rd(root.pcie + 0x12, 2) & 0x800 else "")
                if last_link.get(chain[-1]) != state:
                    rec["slot_link"] = last_link[chain[-1]] = state
                if not gpu.alive():
                    rec["gpu_config"] = "ffff"
                for d in devs:
                    if d.port_type() in (4, 5, 6) and d.alive() and d.rd(0x19, 1) == 0:
                        rec.setdefault("bridge_reset", []).append(d.bdf)
                if ("gpu_config" in rec or "bridge_reset" in rec) and chain[-1] not in dumped:
                    dumped.add(chain[-1])
                    rec["dump"] = f"{args.out}.loss-{time.strftime('%Y%m%dT%H%M%S')}-{chain[-1].replace(':', '')}.json"
                    dump_chain(chain, rec["dump"])
            except OSError as exc:
                rec["error"] = str(exc)
            row[chain[-1]] = rec
        out.write(json.dumps(row) + "\n")
        time.sleep(max(0.0, args.interval - args.burst * len(groups)))


def link_word(dev):
    """Speed, width, Link Training and Data Link Layer Link Active of a port's Link Status."""
    w = os.pread(dev.fd, 2, dev.pcie + 0x12)
    return (w[0] | w[1] << 8) & 0x2BFF


def word_text(v):
    return (f"{SPEED.get(v & 0xF, '?')}x{v >> 4 & 0x3F}" + ("+training" if v & 0x800 else "") + ("" if v & 0x2000 else "+inactive")) if v != 0x2BFF else "ffff"


SLOW_LINES_PER_PERIOD = 10  # 'training took' lines written per port and minute; the minute line counts them all


class SpeedTrack:
    """Turns the stream of link words of one root port into speed changes and training episodes."""

    def __init__(self, bdf, slow_ms):
        self.bdf, self.slow = bdf, slow_ms / 1000
        self.last = self.stable = self.tr_start = None
        self.recent, self.unusual = [], []
        self.reset()

    def reset(self):
        self.up, self.down, self.up_ms, self.down_ms, self.other, self.other_ms = [], [], [], [], 0, []
        self.polls = self.polls_full = self.slow_n = self.slow_written = 0

    def feed(self, t, v, full_speed):
        self.polls += 1
        self.polls_full += (v & 0xF) == full_speed
        if v == self.last:
            return
        self.last = v
        self.recent = (self.recent + [(round(t, 6), word_text(v))])[-40:]
        if v == 0x2BFF or not v & 0x2000:
            self.flag(t, "link inactive" if v != 0x2BFF else "port reads ffff")
            return
        if v & 0x800:
            if self.tr_start is None:
                self.tr_start = t
            return
        dur = t - self.tr_start if self.tr_start is not None else 0.0
        self.tr_start = None
        key = (v & 0xF, v >> 4 & 0x3F)
        if self.stable is not None and key != self.stable:
            (self.up if key[0] > self.stable[0] else self.down).append(t)
            (self.up_ms if key[0] > self.stable[0] else self.down_ms).append(1e3 * dur)
            if key[1] != self.stable[1] or key[0] not in (1, full_speed):
                self.flag(t, f"link at {word_text(v)}")
        elif dur:
            self.other += 1
            self.other_ms.append(1e3 * dur)
        if dur >= self.slow:
            self.slow_n += 1
            if self.slow_written < SLOW_LINES_PER_PERIOD:  # a struggling link has thousands a minute: count, do not flood
                self.slow_written += 1
                self.flag(t, f"training took {1e3 * dur:.1f} ms, link then {word_text(v)}")
        self.stable = key

    def flag(self, t, what):
        self.unusual.append({"what": what, "recent": list(self.recent)})

    def summary(self):
        mx = lambda v: round(max(v), 3) if v else None
        med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None
        return {"up": len(self.up), "down": len(self.down), "up_ms_median": med(self.up_ms), "up_ms_max": mx(self.up_ms),
                "down_ms_median": med(self.down_ms), "down_ms_max": mx(self.down_ms), "other_training": self.other,
                "other_training_ms_max": mx(self.other_ms), "slow_training": self.slow_n, "share_full_speed": round(self.polls_full / self.polls, 4) if self.polls else None,
                "polls": self.polls, "now": word_text(self.last) if self.last is not None else None}


def cmd_speed(args):
    roots = [Dev(chain[0]) for chain in gpu_chains(args.bdf, args.all)]
    full = {d.bdf: d.rd(d.pcie + 0x0C) & 0xF for d in roots}
    tracks = {d.bdf: SpeedTrack(d.bdf, args.slow_ms) for d in roots}
    pc, t0 = time.perf_counter, time.perf_counter()
    if not args.log:
        while pc() - t0 < args.seconds:
            t = pc() - t0
            for d in roots:
                tracks[d.bdf].feed(t, link_word(d), full[d.bdf])
        for d in roots:
            r = tracks[d.bdf].summary()
            print(f"{d.bdf}: {r['up']} changes up and {r['down']} down in {args.seconds:.0f} s; training median/max up {r['up_ms_median']}/{r['up_ms_max']} ms, "
                  f"down {r['down_ms_median']}/{r['down_ms_max']} ms; {r['other_training']} other training episodes (max {r['other_training_ms_max']} ms); "
                  f"{100 * (r['share_full_speed'] or 0):.0f} % of the time at full speed; now {r['now']}; {r['polls'] / args.seconds:.0f} polls/s")
            for u in tracks[d.bdf].unusual[:5]:
                print(f"    UNUSUAL {u['what']}: {u['recent'][-6:]}")
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    out = open(args.log, "a", buffering=1)
    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "start", "ports": list(tracks), "poll_us": args.poll_us, "slow_ms": args.slow_ms}) + "\n")
    nap, mark = args.poll_us / 1e6, pc()
    while True:
        t = pc() - t0
        for d in roots:
            tr = tracks[d.bdf]
            tr.feed(t, link_word(d), full[d.bdf])
            if tr.unusual:
                for u in tr.unusual:
                    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "port": d.bdf, "unusual": u["what"], "recent": u["recent"]}) + "\n")
                tr.unusual = []
        if pc() - mark >= 60:
            mark = pc()
            for d in roots:
                out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "port": d.bdf, **tracks[d.bdf].summary()}) + "\n")
                tracks[d.bdf].reset()
        time.sleep(nap)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("scan", cmd_scan), ("rate", cmd_rate), ("watch", cmd_watch)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--bdf", action="append", help="GPU function to check, e.g. 0000:07:00.0 (default: every slotted display device)")
        p.add_argument("--all", action="store_true", help="include display devices behind a root port without a slot (integrated GPU)")
        if name == "rate":
            p.add_argument("--seconds", type=float, default=10.0)
            p.add_argument("--json", help="also write the counts to this file")
        if name == "watch":
            p.add_argument("--out", required=True)
            p.add_argument("--interval", type=float, default=2.0)
            p.add_argument("--burst", type=float, default=0.1)
    p = sub.add_parser("speed", help="link speed changes and training time at the root ports (reads only)")
    p.add_argument("--bdf", action="append", help="GPU function to check (default: every slotted display device)")
    p.add_argument("--all", action="store_true", help="include display devices behind a root port without a slot")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--log", help="run as a logger and append JSON lines to this file")
    p.add_argument("--poll-us", type=float, default=200.0, help="pause between polls in --log mode")
    p.add_argument("--slow-ms", type=float, default=5.0, help="report training episodes at least this long")
    p.set_defaults(fn=cmd_speed)
    args = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("run as root: extended config space (AER, lane error status) is not readable otherwise")
    args.fn(args)


if __name__ == "__main__":
    main()
