#!/usr/bin/env python3
"""Check a boot's server arguments: preset_identity.py <server.log> <key>=<value>... [--lines <text>=<count>]...

Each key is read from the server_args dump of the log ('key': value); the value compares as text after quotes are
stripped. --lines needs at least <count> lines holding <text>. Prints every check; exit 1 on any mismatch.
"""
import re, sys

data = open(sys.argv[1], "rb").read().decode("utf-8", "replace")
bad = 0
args = sys.argv[2:]
i = 0
while i < len(args):
    a = args[i]
    if a == "--lines":
        text, _, n = args[i + 1].rpartition("=")
        got = sum(1 for line in data.split("\n") if text in line)
        ok = got >= int(n)
        print(f"lines with {text!r}: {got} (need {n}): {'OK' if ok else 'FAIL'}")
        i += 2
    else:
        key, _, want = a.partition("=")
        m = re.search(r"'" + re.escape(key) + r"': ([^,}]+)", data)
        got = m.group(1).strip().strip("'\"") if m else None
        ok = got == want
        print(f"{key}: {got} (want {want}): {'OK' if ok else 'FAIL'}")
        i += 1
    bad += not ok
sys.exit(1 if bad else 0)
