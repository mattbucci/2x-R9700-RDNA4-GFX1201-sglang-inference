#!/usr/bin/env python3
"""Mistral 5 Nano (issue #82), one gfx1201 card, no server. The matrix-instruction read (tl.dot) differed from the
BF16 matmul of the wide-residual read on one element of 3.2e8: a large product on a BF16 rounding tie beside two
small products that nearly cancel. With the streams in k slots 0-2 the instruction returned the sum in which the
two small products are added before they are cut to the alignment unit ("joint"); the matmul returned the sum in
which each is cut on its own ("separate"); slots 13-15 agreed with the matmul.

This test builds that family on purpose (large product on a tie, two small products within 8 units of cancelling,
every choice of which stream is the large one) and reports
  1. which of the two sums the matmul returns, per pair of small streams;
  2. which one tl.dot returns for every ordered placement of the three streams into the 16 k slots;
  3. the placements that equal the matmul on every case.
usage: tie_family_gpu.py <sglang python dir> <out.json> [candidates per configuration, default 6000000]"""
import itertools, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import torch
import triton
import triton.language as tl

H = 3072
BLOCK = 256


@triton.jit
def _place_dot_kernel(x_ptr, f_ptr, out_ptr, n_cols, q0, q1, q2, BLOCK_N: tl.constexpr):
    # Stream s of one token in k slot q_s of B, factor s in k slot q_s of every row of A; other slots zero.
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    c_mask = cols < n_cols
    k = tl.arange(0, 16)
    zf = tl.zeros((16,), dtype=tl.bfloat16)
    f0 = tl.load(f_ptr + 0 * k, mask=k == q0, other=0.0)
    f1 = tl.load(f_ptr + 1 + 0 * k, mask=k == q1, other=0.0)
    f2 = tl.load(f_ptr + 2 + 0 * k, mask=k == q2, other=0.0)
    f = tl.where(k == q0, f0, tl.where(k == q1, f1, tl.where(k == q2, f2, zf)))
    base = x_ptr + row * (3 * n_cols)
    s_of_k = tl.where(k == q0, 0, tl.where(k == q1, 1, 2))
    k_mask = (k == q0) | (k == q1) | (k == q2)
    b = tl.load(base + s_of_k[:, None] * n_cols + cols[None, :], mask=k_mask[:, None] & c_mask[None, :], other=0.0)
    y = tl.max(tl.dot(tl.broadcast_to(f[None, :], (16, 16)), b), axis=0)
    tl.store(out_ptr + row * n_cols + cols, y.to(tl.bfloat16), mask=c_mask)


def place_dot(streams, factors, out, q):
    rows = streams.shape[0]
    _place_dot_kernel[(rows, triton.cdiv(H, BLOCK))](streams, factors, out, H, int(q[0]), int(q[1]), int(q[2]), BLOCK_N=BLOCK,
                                                    num_warps=4, num_stages=1, matrix_instr_nonkdim=16)
    return out


def bf_bits(sign, e, m):
    return ((sign.astype(np.int64) << 15) | ((e.astype(np.int64) + 127) << 7) | (m.astype(np.int64) & 0x7F)).astype(np.uint16)


def parts(bits):
    b = np.asarray(bits, dtype=np.int64)
    return b >> 15, ((b >> 7) & 0xFF) - 127, (b & 0x7F) | 0x80


def to_bf16(total_units, emax):
    """total (integer units of 2^(emax-24)) -> FP32 (nearest even) -> BF16 (nearest even), as bit patterns."""
    u = np.ldexp(total_units.astype(np.float64), (emax - 24).astype(np.int64)).astype(np.float32).view(np.uint32).astype(np.int64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def predict(fbits, xbits):
    """xbits [3, n] -> (separate, joint) BF16 bits: every product cut to the unit on its own, or the exact sum cut."""
    fs, fe, fm = parts(np.asarray(fbits)[:, None]); xs, xe, xm = parts(xbits)
    esum = fe + xe; emax = esum.max(axis=0); d = emax[None, :] - esum
    assert d.max() <= 22, int(d.max())
    q = np.where(fs ^ xs == 1, -1, 1) * ((fm * xm) << (22 - d))          # units * 2^12, exact
    return to_bf16((q >> 12).sum(axis=0), emax), to_bf16(q.sum(axis=0) >> 12, emax)


# Large products on a BF16 tie of their FP32 value: 16-bit mantissa product p = mf * mx.
TIES = {}
for mf in range(128, 256):
    TIES[mf] = [mx for mx in range(128, 256) if ((mf * mx >= 1 << 15) and (mf * mx) & 0xFF == 0x80) or ((mf * mx < 1 << 15) and (mf * mx) & 0x7F == 0x40)]


def build(rng, fbits, w, n_cand, rows):
    """Cases with the large product in stream w. Returns xbits [3, rows * H] and the count of distinct cases."""
    u, v = [i for i in range(3) if i != w]
    fs, fe, fm = parts(np.asarray(fbits))
    sol = np.array(TIES[int(fm[w])])
    if not len(sol): return None                                         # no product of this factor lies on a tie
    x = np.zeros((3, n_cand), dtype=np.uint16)
    exw = rng.integers(-2, 11, n_cand); emax = fe[w] + exw
    x[w] = bf_bits(rng.integers(0, 2, n_cand), exw, sol[rng.integers(0, len(sol), n_cand)])
    du = rng.integers(10, 22, n_cand); dv = np.clip(du + rng.integers(-1, 2, n_cand), 10, 22)
    su = rng.integers(0, 2, n_cand)
    x[u] = bf_bits(su, emax - du - fe[u], rng.integers(128, 256, n_cand))
    x[v] = bf_bits(1 - su, emax - dv - fe[v], rng.integers(128, 256, n_cand))
    _, xe, xm = parts(x); xs = x.astype(np.int64) >> 15
    d = emax[None, :] - (fe[:, None] + xe)
    q = np.where(xs == 1, -1, 1) * ((fm[:, None] * xm) << (22 - d))
    near = np.abs(q[u] + q[v]) <= (8 << 12)
    x = x[:, near]
    sep, joint = predict(fbits, x)
    differ = np.flatnonzero(sep != joint); same = np.flatnonzero(sep == joint)
    n = rows * H
    keep = np.concatenate([differ[: n // 2], same[: n - min(len(differ), n // 2)]])
    distinct = len(keep)
    keep = np.resize(keep, n)                                            # repeat cases to fill the tensor
    return x[:, keep], distinct, int((sep[keep[:distinct]] != joint[keep[:distinct]]).sum())


def main():
    out_path = sys.argv[2]; n_cand = int(sys.argv[3]) if len(sys.argv) > 3 else 6_000_000
    # The element found on the card: separate -> 50361 (the matmul), joint -> 50360 (tl.dot, slots 0-2).
    s, j = predict([15507, 16121, 16246], np.array([[16421], [48579], [50368]], dtype=np.uint16))
    assert (int(s[0]), int(j[0])) == (50361, 50360), (s, j)
    dev = torch.device("cuda"); rng = np.random.default_rng(82); rows = 64
    def gpu(a, shape): return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16).reshape(shape).to(dev)
    factor_sets = [[15507, 16121, 16246]]
    while len(factor_sets) < 6:
        m = rng.integers(128, 256, 3); e = rng.integers(-6, 0, 3)
        if all(TIES[int(v)] for v in m): factor_sets.append([int(b) for b in bf_bits(np.zeros(3, dtype=np.int64), e, m)])
    places = list(itertools.permutations(range(16), 3))
    report = {"factor_sets": factor_sets, "configs": [], "rows": rows, "hidden": H}
    # per placement: cases (all configurations) unequal to the matmul; per (role, placement): separate / joint hits
    unequal = torch.zeros(len(places), dtype=torch.int64, device=dev)
    hit = torch.zeros(3, len(places), 2, dtype=torch.int64, device=dev)
    matmul_rows = []
    for fi, fb in enumerate(factor_sets):
        factors = gpu(np.array(fb, dtype=np.uint16), (3,))
        for w in range(3):
            built = build(rng, fb, w, n_cand, rows)
            if built is None:
                print(f"factors {fi} large stream {w}: no product of this factor lies on a tie, skipped", flush=True); continue
            xb, distinct, n_diff = built
            sep, joint = predict(fb, xb)
            streams = gpu(xb.reshape(3, rows, H).transpose(1, 0, 2), (rows, 3, H))
            sep_t = torch.from_numpy(sep.view(np.int16)).reshape(rows, H).to(dev); joint_t = torch.from_numpy(joint.view(np.int16)).reshape(rows, H).to(dev)
            diff_t = sep_t != joint_t
            want = torch.matmul(factors, streams).view(torch.int16)
            again = torch.matmul(factors, streams).view(torch.int16)
            row = {"factors": fb, "large_stream": w, "distinct_cases": distinct, "cases_where_the_two_sums_differ": n_diff,
                   "elements": rows * H, "elements_differ": int(diff_t.sum()),
                   "matmul_equals_separate_where_differ": int(((want == sep_t) & diff_t).sum()),
                   "matmul_equals_joint_where_differ": int(((want == joint_t) & diff_t).sum()),
                   "matmul_equals_neither": int(((want != sep_t) & (want != joint_t)).sum()),
                   "matmul_repeat_unequal": int((want != again).sum())}
            out = torch.empty(rows, H, dtype=torch.bfloat16, device=dev)
            for pi, q in enumerate(places):
                got = place_dot(streams, factors, out, q).view(torch.int16)
                unequal[pi] += (got != want).sum()
                hit[w, pi, 0] += ((got == sep_t) & diff_t).sum(); hit[w, pi, 1] += ((got == joint_t) & diff_t).sum()
            torch.cuda.synchronize()
            report["configs"].append(row); matmul_rows.append(row)
            print(f"factors {fi} large stream {w}: {distinct} cases ({n_diff} where the sums differ); matmul = separate on "
                  f"{row['matmul_equals_separate_where_differ']}, = joint on {row['matmul_equals_joint_where_differ']} of {row['elements_differ']} "
                  f"elements; neither on {row['matmul_equals_neither']}; repeat unequal {row['matmul_repeat_unequal']}", flush=True)
    unequal = unequal.cpu().numpy(); hit = hit.cpu().numpy()
    # slot map: small streams in slots (i, j), by the large stream's slot l
    print("\ntl.dot by the slots of the two small streams (S = each cut on its own, J = added first, x = depends on the "
          "large stream's slot or the stream order, . = same slot):")
    grid = {}
    for w in range(3):
        u, v = [i for i in range(3) if i != w]
        for pi, q in enumerate(places):
            a, b = sorted((q[u], q[v]))
            s_hits, j_hits = int(hit[w, pi, 0]), int(hit[w, pi, 1])
            kind = "S" if j_hits == 0 and s_hits > 0 else "J" if s_hits == 0 and j_hits > 0 else "m"
            grid.setdefault((a, b), set()).add(kind)
    print("     " + " ".join(f"{j:2d}" for j in range(16)))
    for i in range(16):
        print(f"  {i:2d} " + " ".join("  ." if i == j else "  " + (next(iter(grid[tuple(sorted((i, j)))])) if len(grid[tuple(sorted((i, j)))]) == 1 else "x") for j in range(16)))
    report["slot_pairs"] = {f"{a},{b}": sorted(k) for (a, b), k in sorted(grid.items())}
    good = [places[i] for i in np.flatnonzero(unequal == 0)]
    print(f"\nplacements equal to the matmul on every element of every configuration: {len(good)} of {len(places)}")
    print("  first:", good[:24])
    for q in ((0, 1, 2), (13, 14, 15), (5, 6, 7), (0, 2, 4), (0, 4, 8), (1, 2, 3)):
        print(f"  slots {q}: {int(unequal[places.index(q)])} elements unequal to the matmul")
    report["placements_equal"] = [list(q) for q in good]
    report["unequal_by_placement"] = {",".join(map(str, places[i])): int(unequal[i]) for i in range(len(places)) if places[i][0] < places[i][1] < places[i][2]}
    with open(out_path, "w") as f:
        json.dump(report, f)
    print("TIE FAMILY GPU TEST DONE")


if __name__ == "__main__":
    main()
