"""Verdict for pages_ab.sh. hugetlb wins when every hugetlb arm logged the hugetlb table on both ranks with no fallback,
booted fast, kept every eviction round under FAST_MS, and its median round p50 is within 3 % of the default arms'
fast-round median. Writes <dir>/verdict (first line hugetlb | default) and prints the per-arm table.
usage: pages_verdict.py <pages-ab dir> [fast_ms=20]"""
import glob
import os
import re
import statistics as st
import sys

L = sys.argv[1]
FAST = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
arms = {}
for d in sorted(glob.glob(f"{L}/pages-*")):
    tag = os.path.basename(d)
    mode = tag.split("-")[1]
    LOGS = os.environ.get("QWEN4_LOGS", "/data/logs/qwen4")
    srv = f"{LOGS}/{tag}/server.log"
    drv = f"{LOGS}/{tag}/driver.log"
    s = open(srv, "rb").read().decode(errors="replace") if os.path.exists(srv) else ""
    dv = open(drv).read() if os.path.exists(drv) else ""
    m = re.findall(r"fast check attempt \d+: step p50 ([0-9.]+) ms", dv)
    rounds = []
    if os.path.exists(f"{d}/rounds.tsv"):
        for line in open(f"{d}/rounds.tsv").read().splitlines()[1:]:
            f = line.split()
            if len(f) >= 5 and f[1] != "abort":
                ev = lambda x: sum(int(v.split("=")[1]) for v in x.split(",") if "=" in v)
                rounds.append({"trig": f[1], "p50": float(f[4]), "kfd_delta": ev(f[3]) - ev(f[2])})
    arms[tag] = {"mode": mode, "hugetlb_lines": s.count("PLE table: host pages hugetlb"), "fallbacks": s.count("MAP_HUGETLB of"),
                 "boot_p50": float(m[-1]) if m else None, "boot_fail": "BOOT FAIL" in dv, "rounds": rounds}
reasons = []
H = [a for a in arms.values() if a["mode"] == "hugetlb"]
D = [a for a in arms.values() if a["mode"] == "default"]
for t, a in arms.items():
    rs = a["rounds"]
    slow = sum(r["p50"] >= FAST for r in rs)
    print(f"{t:22} boot_p50 {a['boot_p50']} rounds {len(rs)} slow {slow} p50s {[r['p50'] for r in rs]} kfd_deltas {[r['kfd_delta'] for r in rs]}"
          f" hugetlb_lines {a['hugetlb_lines']} fallbacks {a['fallbacks']}{' BOOT FAIL' if a['boot_fail'] else ''}")
ok = bool(H)
for a in H:
    if a["boot_fail"] or a["hugetlb_lines"] < 2 or a["fallbacks"]:
        ok = False; reasons.append("a hugetlb arm failed or fell back")
    if a["boot_p50"] is None or a["boot_p50"] >= FAST:
        ok = False; reasons.append("a hugetlb boot was slow")
    if not a["rounds"] or any(r["p50"] >= FAST for r in a["rounds"]):
        ok = False; reasons.append("a hugetlb round was slow or missing")
hp = [r["p50"] for a in H for r in a["rounds"] if r["p50"] < FAST]
dp = [r["p50"] for a in D for r in a["rounds"] if r["p50"] < FAST]
if ok and hp and dp and st.median(hp) > 1.03 * st.median(dp):
    ok = False; reasons.append(f"hugetlb fast median {st.median(hp):.2f} > 1.03 x default {st.median(dp):.2f}")
dslow = sum(r["p50"] >= FAST for a in D for r in a["rounds"])
verdict = "hugetlb" if ok else "default"
summary = (f"{verdict}\nhugetlb fast-round median {st.median(hp) if hp else None} ms, default {st.median(dp) if dp else None} ms; "
           f"default slow rounds {dslow}/{sum(len(a['rounds']) for a in D)}; {'; '.join(reasons) or 'all hugetlb gates passed'}\n")
open(f"{L}/verdict.tmp", "w").write(summary); os.replace(f"{L}/verdict.tmp", f"{L}/verdict")
print("VERDICT", summary.replace("\n", " | "))
