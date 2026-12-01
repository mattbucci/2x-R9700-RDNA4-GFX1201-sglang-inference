#!/usr/bin/env python3
"""CPU contract of the Inkling 2 LoopCD guide and its device-side thinking flags (patch 149).

    python scripts/test/test_inkling2_loopcd.py            # SGLANG_DIR selects the tree (default /data/sgl-v0523)

The module under test imports torch alone, so it is loaded by path: no server, no GPU. `--device cuda` repeats every
case on a card (the in-place aliasing of the guide and the indexed writes of the flag table are device kernels there).
"""

import importlib.util
import os
import pathlib
import random
import sys
import unittest

import torch

TREE = pathlib.Path(os.environ.get("SGLANG_DIR", "/data/sgl-v0523"))
PATH = TREE / "python/sglang/srt/models/inkling_common/inkling2_loopcd.py"
DEVICE = "cpu"

spec = importlib.util.spec_from_file_location("inkling2_loopcd", PATH)
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)

FIRST, THINK, CLOSE = cd.FIRST_CONTROL_TOKEN, cd.THINKING_TOKEN, 200_004
VOCAB = 200_058


def logits(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return (30.0 * torch.tanh(torch.randn(rows, VOCAB, generator=g) * 0.4)).to(DEVICE)


def stream(n, rng, start_thinking=False):
    """Token ids with control tokens sprinkled in; a thinking block opens and closes now and then."""
    out = []
    for _ in range(n):
        r = rng.random()
        out.append(THINK if r < 0.06 else CLOSE if r < 0.12 else 200_010 if r < 0.14 else rng.randrange(0, FIRST))
    return out


class GuideTest(unittest.TestCase):
    def reference_guide(self, final, ref, strength):
        p = torch.softmax(final.double(), -1).topk(2, -1).values
        w = strength * (1.0 - (p[:, :1] - p[:, 1:]))
        return final.double() + w * (final.double() - ref.double()), w

    def test_guide_every_token_matches_the_formula(self):
        final, ref = logits(5, 1), logits(5, 2)
        want, w = self.reference_guide(final, ref, 0.5)
        self.assertTrue(bool((w > 0.05).all()))
        got = cd.guide_(final.clone(), ref.clone(), None, strength=0.5)
        self.assertLess((got.double() - want).abs().max().item(), 1e-4)

    def test_confident_rows_are_guided_less(self):
        final, ref = logits(2, 3), logits(2, 4)
        final[0, 17] = 60.0  # one token holds the whole probability
        got = cd.guide_(final.clone(), ref.clone(), None, strength=0.5)
        self.assertLess((got[0] - final[0]).abs().max().item(), 1e-3)
        self.assertGreater((got[1] - final[1]).abs().max().item(), 1.0)

    def test_thinking_rows_and_control_tokens_keep_the_final_logits(self):
        final, ref = logits(6, 5), logits(6, 6)
        thinking = torch.tensor([True, False, True, False, False, True], device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.5)
        self.assertTrue(torch.equal(got[thinking], final[thinking]))
        self.assertTrue(torch.equal(got[:, FIRST:], final[:, FIRST:]))
        self.assertFalse(torch.equal(got[~thinking][:, :FIRST], final[~thinking][:, :FIRST]))

    def test_ordinary_tokens_keep_their_mass_and_the_guided_shape(self):
        final, ref = logits(4, 7), logits(4, 8)
        # control tokens that matter: the renormalisation must leave their probabilities alone
        final[:, FIRST + 6] = 25.0
        thinking = torch.zeros(4, dtype=torch.bool, device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.5)
        want, _ = self.reference_guide(final, ref, 0.5)
        mass = lambda x: torch.logsumexp(x[:, :FIRST].double(), -1)
        self.assertLess((mass(got) - mass(final)).abs().max().item(), 1e-4)
        shift = got[:, :FIRST].double() - want[:, :FIRST]
        self.assertLess((shift - shift[:, :1]).abs().max().item(), 1e-4)
        p_got, p_final = torch.softmax(got.double(), -1), torch.softmax(final.double(), -1)
        self.assertLess((p_got[:, FIRST:] - p_final[:, FIRST:]).abs().max().item(), 1e-7)

    def test_strength_zero_is_the_final_logits_bit_for_bit(self):
        for thinking in (None, torch.zeros(3, dtype=torch.bool, device=DEVICE)):
            final, ref = logits(3, 9), logits(3, 10)
            got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.0)
            self.assertTrue(torch.equal(got, final))

    def test_guide_is_in_place(self):
        final, ref = logits(2, 11), logits(2, 12)
        self.assertIs(cd.guide_(final, ref, torch.zeros(2, dtype=torch.bool, device=DEVICE)), final)


class GuideOptionsTest(unittest.TestCase):
    """Fixed strength, per-row strength and the plausibility cutoff (patch 153)."""

    def test_fixed_strength_ignores_the_margin(self):
        final, ref = logits(3, 11), logits(3, 12)
        final[0, 17] = 60.0  # a confident row is pushed as hard as the others
        got = cd.guide_(final.clone(), ref.clone(), None, strength=0.3, adaptive=False, alpha=0.0)
        want = final.double() + 0.3 * (final.double() - ref.double())
        self.assertLess((got.double() - want).abs().max().item(), 1e-4)

    def test_one_strength_per_row(self):
        final, ref = logits(3, 13), logits(3, 14)
        strength = torch.tensor([[0.0], [0.25], [1.0]], device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), None, strength=strength, adaptive=True, alpha=0.0)
        self.assertTrue(torch.equal(got[0], final[0]))
        for row, value in ((1, 0.25), (2, 1.0)):
            want = cd.guide_(final[row : row + 1].clone(), ref[row : row + 1].clone(), None, strength=value, adaptive=True, alpha=0.0)
            self.assertLess((got[row] - want[0]).abs().max().item(), 1e-5)
        thinking = torch.zeros(3, dtype=torch.bool, device=DEVICE)
        kept = cd.guide_(final.clone(), ref.clone(), thinking, strength=strength, adaptive=True, alpha=0.0)
        self.assertLess((kept[0] - final[0]).abs().max().item(), 1e-4)

    def test_cutoff_masks_what_the_final_pass_finds_implausible(self):
        final, ref = logits(4, 15), logits(4, 16)
        final[:, 5] = 60.0  # two leaders per row; every other token is implausible
        final[:, 9] = 59.0
        ref[:, 123] -= 500.0  # the reference would push an implausible token to the top
        plausible = final >= final.max(-1, keepdim=True).values + torch.log(torch.tensor(0.1))
        self.assertTrue(bool(plausible[:, 9].all()) and not bool(plausible[:, 123].any()))
        loose = cd.guide_(final.clone(), ref.clone(), None, strength=1.0, adaptive=False, alpha=0.0)
        self.assertTrue(bool((loose.argmax(-1) == 123).all()))
        got = cd.guide_(final.clone(), ref.clone(), None, strength=1.0, adaptive=False, alpha=0.1)
        self.assertTrue(bool(torch.isinf(got[~plausible]).all()) and bool(torch.isfinite(got[plausible]).all()))
        self.assertLess((got[plausible] - loose[plausible]).abs().max().item(), 1e-5)

    def test_cutoff_keeps_control_tokens_and_the_ordinary_mass(self):
        final, ref = logits(3, 17), logits(3, 18)
        final[0, 5] += 40.0
        final[1, FIRST + 3] += 60.0  # only a control token is plausible: nothing to guide
        final[2, 7] += 40.0
        thinking = torch.tensor([False, False, True], device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.5, adaptive=True, alpha=0.1)
        self.assertTrue(torch.equal(got[:, FIRST:], final[:, FIRST:]))
        self.assertTrue(torch.equal(got[1], final[1]) and torch.equal(got[2], final[2]))
        self.assertTrue(bool(torch.isfinite(got).any(-1).all()) and not bool(torch.isnan(got).any()))
        self.assertTrue(bool(torch.isinf(got[0, :FIRST]).any()))
        mass = lambda x: torch.logsumexp(x[:, :FIRST].double(), -1)
        self.assertLess((mass(got) - mass(final)).abs().max().item(), 1e-4)


class ContrastHiddenTest(unittest.TestCase):
    """LoopCD-Hidden: the loop's states pushed away from the first pass's (patch 153)."""

    def states(self, seed, rows=5, hidden=64, n=4, dtype=torch.bfloat16):
        g = torch.Generator().manual_seed(seed)
        return [torch.randn(rows, hidden, generator=g).to(dtype).to(DEVICE) for _ in range(n)]

    def test_formula_per_row_and_shared_states_untouched(self):
        shared = self.states(1, n=2)
        last, first = self.states(2), self.states(3)
        weight = torch.tensor([0.0, 0.25, 0.25, 1.0, 0.0], device=DEVICE)
        hidden, blocks = cd.contrast_hidden(last[0], [*shared, *last[1:]], first[0], [*shared, *first[1:]], weight)
        self.assertIs(blocks[0], shared[0])
        self.assertIs(blocks[1], shared[1])
        for got, a, b in zip([hidden, *blocks[2:]], last, first):
            self.assertEqual(got.dtype, a.dtype)
            want = (a.float() + weight[:, None] * (a.float() - b.float())).to(a.dtype)
            self.assertTrue(torch.equal(got, want))
            self.assertTrue(torch.equal(got[0], a[0]) and torch.equal(got[4], a[4]))  # weight 0: bit for bit
            self.assertFalse(torch.equal(got[1], a[1]))

    def test_block_lists_must_line_up(self):
        last, first = self.states(4), self.states(5)
        with self.assertRaises(ValueError):
            cd.contrast_hidden(last[0], last[1:], first[0], first[2:], torch.zeros(5, device=DEVICE))


class RequestRowsTest(unittest.TestCase):
    """The row layout the model hands to the flags and to the guide, per forward mode."""

    def t(self, values):
        return torch.tensor(values, dtype=torch.int32, device=DEVICE)

    def test_decode_rows_are_one_per_request_and_all_sampled(self):
        slots, first, sampled = cd.request_rows(3, self.t([4, 2, 0]))
        self.assertEqual((slots.tolist(), first.tolist(), sampled), ([4, 2, 0], [0, 1, 2], None))

    def test_verify_blocks_share_their_first_row(self):
        slots, first, sampled = cd.request_rows(8, self.t([5, 3]))
        self.assertEqual(slots.tolist(), [5] * 4 + [3] * 4)
        self.assertEqual(first.tolist(), [0] * 4 + [4] * 4)
        self.assertIsNone(sampled)

    def test_prefill_is_ragged_and_samples_each_last_row(self):
        for lens in ([3, 1, 4], self.t([3, 1, 4])):
            slots, first, sampled = cd.request_rows(8, self.t([7, 1, 2]), lens)
            self.assertEqual(slots.tolist(), [7, 7, 7, 1, 2, 2, 2, 2])
            self.assertEqual(first.tolist(), [0, 0, 0, 3, 4, 4, 4, 4])
            self.assertEqual(sampled.tolist(), [2, 3, 7])

    def test_layout_feeds_the_flags(self):
        """A two-request prefill, then verify blocks of four: the flags of the sampled rows."""
        engine = Engine()
        a, b = [5, THINK, 6], [7, 8, 9, 10]
        engine.map(2, 0, engine.take(11))
        engine.map(6, 0, engine.take(12))
        ids = torch.tensor(a + b, dtype=torch.int64, device=DEVICE)
        pos = torch.tensor([0, 1, 2, 0, 1, 2, 3], dtype=torch.int64, device=DEVICE)
        slots, first, sampled = cd.request_rows(7, self.t([2, 6]), [3, 4])
        flags = engine.state.rows(ids, pos, slots, first, engine.req_to_token)
        self.assertEqual(flags[sampled].tolist(), [True, False])
        ids = torch.tensor([6, 6, CLOSE, 6, 9, THINK, 9, 9], dtype=torch.int64, device=DEVICE)
        pos = torch.tensor([3, 4, 5, 6, 4, 5, 6, 7], dtype=torch.int64, device=DEVICE)
        slots, first, sampled = cd.request_rows(8, self.t([2, 6]))
        flags = engine.state.rows(ids, pos, slots, first, engine.req_to_token)
        self.assertEqual(flags.tolist(), [True, True, False, False, False, True, True, True])


class Engine:
    """The slice of the serving engine the flags depend on: request slots, the request-to-token table and a KV id
    allocator that hands freed ids out again. Slot 0 and id 0 are the padding row and the padding id."""

    def __init__(self, slots=8, context=700, tokens=6000, seed=0):
        self.rng = random.Random(seed)
        self.req_to_token = torch.zeros(slots + 1, context, dtype=torch.int32, device=DEVICE)
        self.free = list(range(1, tokens))
        self.rng.shuffle(self.free)
        self.holders = {}
        self.state = cd.ThinkingState(tokens, DEVICE)

    def take(self, n):
        ids = [self.free.pop() for _ in range(n)]
        for i in ids:
            self.holders[i] = 1
        return ids

    def hold(self, ids):
        for i in ids:
            self.holders[i] += 1

    def drop(self, ids):
        for i in ids:
            self.holders[i] -= 1
            if not self.holders[i]:
                del self.holders[i]
                self.free.insert(self.rng.randrange(len(self.free) + 1), i)

    def map(self, slot, at, ids):
        self.req_to_token[slot, at : at + len(ids)] = torch.tensor(ids, dtype=torch.int32, device=DEVICE)

    def forward(self, parts, pads=0):
        """One forward over (slot, first position, tokens) per request, positions mapped; flags per request."""
        ids, pos, slots, first = [], [], [], []
        for slot, start, tokens in parts:
            first += [len(ids)] * len(tokens)
            pos += range(start, start + len(tokens))
            slots += [slot] * len(tokens)
            ids += tokens
        for _ in range(pads):  # graph padding: the padding slot, position 0, any token
            first.append(len(ids))
            pos.append(0)
            slots.append(0)
            ids.append(THINK)
        t = lambda v: torch.tensor(v, dtype=torch.int64, device=DEVICE)
        flags = self.state.rows(t(ids), t(pos), t(slots), t(first), self.req_to_token).tolist()
        out, at = [], 0
        for _, _, tokens in parts:
            out.append(flags[at : at + len(tokens)])
            at += len(tokens)
        return out


class ThinkingStateTest(unittest.TestCase):
    def prefill(self, engine, slot, tokens, hit=(), chunks=1):
        """Prefill ``tokens`` into ``slot`` behind a cached prefix of ids ``hit``; ids and the flags of the new rows."""
        ids = list(hit) + engine.take(len(tokens) - len(hit))
        engine.hold(hit)
        engine.map(slot, 0, ids)
        flags, at = [], len(hit)
        step = -(-(len(tokens) - at) // chunks)
        while at < len(tokens):
            flags += engine.forward([(slot, at, tokens[at : at + step])])[0]
            at += step
        return ids, flags

    def test_scan_reference_cases(self):
        self.assertEqual(cd.scan_thinking([5, THINK, 7, 8, CLOSE, 9], False), (False, True, True, True, False, False))
        self.assertEqual(cd.scan_thinking([5, 6, CLOSE, 7], True), (True, True, False, False))
        self.assertEqual(cd.scan_thinking([CLOSE, 5], False), (False, False))

    def test_decode_rows_chain_per_request(self):
        rng = random.Random(0)
        engine, slots = Engine(), [3, 1, 7]
        streams = [stream(200, rng) for _ in slots]
        want = [cd.scan_thinking(s, False) for s in streams]
        for i in range(200):
            for slot in slots:
                engine.map(slot, i, engine.take(1))
            got = engine.forward([(slot, i, [s[i]]) for slot, s in zip(slots, streams)], pads=i % 3)
            self.assertEqual([g[0] for g in got], [w[i] for w in want], i)

    def test_ragged_prefill_chunks_then_decode(self):
        rng = random.Random(1)
        engine = Engine()
        a, b = stream(57, rng), stream(23, rng)
        want_a, want_b = cd.scan_thinking(a, False), cd.scan_thinking(b, False)
        engine.map(4, 0, engine.take(57))
        engine.map(2, 0, engine.take(23))
        # two requests, ragged chunks: a in 20 + 30 + 7 rows, b in 23 + 0
        got = engine.forward([(4, 0, a[:20]), (2, 0, b)])
        self.assertEqual(got, [list(want_a[:20]), list(want_b)])
        self.assertEqual(engine.forward([(4, 20, a[20:50])]), [list(want_a[20:50])])
        self.assertEqual(engine.forward([(4, 50, a[50:])]), [list(want_a[50:])])
        more = stream(40, rng)
        want = cd.scan_thinking(more, want_a[-1])
        for i, token in enumerate(more):
            engine.map(4, 57 + i, engine.take(1))
            self.assertEqual(engine.forward([(4, 57 + i, [token])]), [[want[i]]])

    def test_a_prefix_cache_hit_inherits_from_the_cached_token(self):
        """The new rows hold no control token: the flag comes from the cached prefix, whatever the slot did before."""
        engine = Engine()
        ids, flags = self.prefill(engine, 1, [5, THINK, 6, 7])
        self.assertEqual(flags, [False, True, True, True])
        # a second request in another slot hits the first three tokens and adds plain rows
        _, flags = self.prefill(engine, 5, [5, THINK, 6, 8, 9], hit=ids[:3])
        self.assertEqual(flags, [True, True])
        # ... and one that hits only the token before the block opened
        _, flags = self.prefill(engine, 6, [5, 8, 9], hit=ids[:1])
        self.assertEqual(flags, [False, False])
        # the first slot again, for an unrelated prompt: nothing of its last request leaks in
        other, flags = self.prefill(engine, 1, [7, 7, 7, 7, 7])
        self.assertEqual(flags, [False] * 5)
        # a retracted request resumes in a new slot by prefilling its last token again
        engine.map(3, 0, ids)
        self.assertEqual(engine.forward([(3, 3, [7])]), [[True]])

    def test_a_control_token_of_the_neighbouring_request_does_not_leak(self):
        engine = Engine()
        engine.map(6, 0, engine.take(2))
        engine.map(8, 0, engine.take(2))
        self.assertEqual(engine.forward([(6, 0, [5, THINK]), (8, 0, [7, 8])]), [[False, True], [False, False]])

    def test_a_reused_id_does_not_carry_its_last_flag(self):
        engine = Engine(tokens=4)  # three ids: every request reuses them
        ids, flags = self.prefill(engine, 1, [THINK, 5, 6])
        self.assertEqual(flags, [True, True, True])
        engine.drop(ids)
        for slot in (1, 2):
            ids, flags = self.prefill(engine, slot, [5, 6, 7])
            self.assertEqual(flags, [False, False, False])
            engine.drop(ids)

    def test_verify_blocks_with_partial_accepts(self):
        """DSpark verify: row 0 is the last committed token, the drafts follow. The rejected rows keep their ids for
        the next block, which starts right behind the last committed row."""
        rng = random.Random(2)
        for width in (1, 2, 4, 8, 16):
            engine, slots = Engine(), [2, 5]
            truth = [stream(400, rng) for _ in slots]
            want = [cd.scan_thinking(s, False) for s in truth]
            for slot, s in zip(slots, truth):
                engine.map(slot, 0, engine.take(400))
            engine.forward([(slot, 0, s[:9]) for slot, s in zip(slots, truth)])
            start = [9, 9]
            while max(start) + width < 380:
                parts, accepts = [], []
                for r in range(2):
                    accept = rng.randrange(0, width)  # drafts accepted: rows 0..accept are committed
                    block = truth[r][start[r] : start[r] + width]
                    for j in range(accept + 1, width):  # rejected drafts: anything, control tokens included
                        block[j] = rng.choice([THINK, CLOSE, 11, 12])
                    parts.append((slots[r], start[r], block))
                    accepts.append(accept)
                got = engine.forward(parts, pads=rng.randrange(3))
                for r in range(2):
                    kept = accepts[r] + 1
                    self.assertEqual(got[r][:kept], list(want[r][start[r] : start[r] + kept]), (width, start[r]))
                    start[r] += kept

    def test_width_changes_between_forwards(self):
        """The adaptive policy changes the verify width from step to step (patch 148), down to plain decode rows."""
        rng = random.Random(3)
        engine = Engine()
        truth = stream(600, rng)
        want = cd.scan_thinking(truth, False)
        engine.map(3, 0, engine.take(600))
        at = 0
        while at + 16 < 600:
            width = rng.choice([1, 1, 2, 4, 8, 16])
            accept = rng.randrange(0, width)
            block = truth[at : at + width]
            for j in range(accept + 1, width):
                block[j] = THINK
            got = engine.forward([(3, at, block)])[0]
            self.assertEqual(got[: accept + 1], list(want[at : at + accept + 1]))
            at += accept + 1

    def test_random_serving_history(self):
        """Requests come and go over a small id pool: prefix-cache hits at any length, chunked prefill, batched
        decode and verify steps of changing width, retraction, eviction. Every committed row's flag is the scan of
        its request's whole token history."""
        for seed in range(6):
            rng = random.Random(100 + seed)
            engine = Engine(slots=6, context=700, tokens=2500, seed=seed)
            live, cache, checked, hits = {}, [], 0, 0
            for _ in range(700):
                op = rng.random()
                idle = [s for s in range(1, 7) if s not in live]
                if idle and (op < 0.12 or not live):
                    slot, hit = rng.choice(idle), ()
                    tokens = stream(rng.randrange(1, 60), rng)
                    if cache and rng.random() < 0.7:  # continue a cached history from any of its lengths
                        old_tokens, old_ids = rng.choice(cache)
                        n = rng.randrange(1, len(old_tokens) + 1)
                        hit = old_ids[:n]
                        tokens = old_tokens[:n] + [rng.randrange(0, FIRST) for _ in range(rng.randrange(1, 4))] + tokens
                        hits += 1
                    ids, flags = self.prefill(engine, slot, tokens, hit=hit, chunks=rng.randrange(1, 4))
                    want = cd.scan_thinking(tokens, False)
                    self.assertEqual(flags, list(want[len(hit) :]), (seed, "prefill"))
                    checked += len(flags)
                    live[slot] = {"tokens": tokens, "ids": ids, "spare": [], "left": rng.randrange(1, 120)}
                elif live and op < 0.9:
                    batch = rng.sample(sorted(live), rng.randrange(1, len(live) + 1))
                    width = rng.choice([1, 1, 2, 4, 8])
                    parts, plan = [], []
                    for slot in batch:
                        req = live[slot]
                        at = len(req["tokens"])
                        accept = rng.randrange(0, width)
                        block = stream(width, rng)
                        junk = block[: accept + 1] + [rng.choice([THINK, CLOSE, 11]) for _ in range(width - accept - 1)]
                        ids = req["spare"] + engine.take(max(0, width - len(req["spare"])))
                        engine.map(slot, at, ids[:width])
                        parts.append((slot, at, junk))
                        plan.append((slot, block[: accept + 1], ids, accept + 1))
                    got = engine.forward(parts, pads=rng.randrange(3))
                    for (slot, kept, ids, n), flags in zip(plan, got):
                        req = live[slot]
                        want = cd.scan_thinking(kept, cd.scan_thinking(req["tokens"], False)[-1])
                        self.assertEqual(flags[:n], list(want), (seed, "block", width))
                        checked += n
                        req["tokens"] += kept
                        req["ids"] += ids[:n]
                        req["spare"] = ids[n:]
                        req["left"] -= n
                if live and (op >= 0.9 or min(r["left"] for r in live.values()) <= 0 or max(len(r["tokens"]) for r in live.values()) > 600):
                    # finish or retract the longest-running request: its history stays in the cache
                    slot = min(live, key=lambda s: live[s]["left"])
                    req = live.pop(slot)
                    engine.drop(req["spare"])
                    cache.append((req["tokens"], req["ids"]))
                    if len(cache) > 4:  # eviction: ids no request holds go back to the pool
                        engine.drop(cache.pop(rng.randrange(len(cache)))[1])
            self.assertGreater(checked, 3000)
            self.assertGreater(hits, 10)

    def test_out_of_range_rows_are_clamped_not_out_of_bounds(self):
        engine = Engine(tokens=16)
        engine.req_to_token[1, 0] = 999  # an id past the table
        t = lambda v: torch.tensor(v, dtype=torch.int64, device=DEVICE)
        got = engine.state.rows(t([THINK, 5]), t([0, 100_000]), t([1, 500]), t([0, 1]), engine.req_to_token)
        self.assertEqual(got.tolist()[0], True)


class LazyStashTest(unittest.TestCase):
    """The ring of first-pass states behind lazy mode (rows of put-off positions)."""

    def make(self, lanes=2, capacity=8):
        return cd.LazyStash(6, 4, 5, DEVICE, lanes=lanes, capacity=capacity)

    def step(self, stash, slots, firsts, width, live=None, tag=0.0):
        """One verify-shaped step: ``width`` rows per request, state value = tag + position."""
        slot_rows = torch.tensor(slots, device=DEVICE).repeat_interleave(width)
        positions = torch.cat([torch.arange(f, f + width) for f in firsts]).to(DEVICE)
        states = (tag + positions.float())[:, None, None].expand(-1, 4, 5)
        stash.live_rows.fill_(positions.numel() if live is None else live)
        stash.write(slot_rows, positions, states)

    def test_rows_come_back_by_position_after_partial_accepts(self):
        stash = self.make()
        stash.open(3, 10)
        self.step(stash, [3], [10], 4, tag=100.0)  # accepts 2: the next block starts at 12
        self.step(stash, [3], [12], 4, tag=200.0)
        got = stash.read(3, 10, 16)[:, 0, 0].float().tolist()
        self.assertEqual(got, [110.0, 111.0, 212.0, 213.0, 214.0, 215.0])

    def test_the_ring_wraps(self):
        stash = self.make(capacity=8)
        stash.open(1, 30)
        self.step(stash, [1], [30], 8)
        self.assertEqual(stash.read(1, 30, 38)[:, 0, 0].float().tolist(), [float(p) for p in range(30, 38)])
        self.assertTrue(stash.room(1, 30, 8))
        self.assertFalse(stash.room(1, 31, 8))

    def test_requests_keep_apart_and_padded_rows_land_in_the_dump(self):
        stash = self.make()
        stash.open(0, 16)
        stash.open(4, 16)
        self.step(stash, [0, 4], [16, 16], 2, tag=0.0)
        before = stash.read(0, 16, 18).clone()
        # a graph padded to three requests: the pad rows repeat slot 0 at position 16
        self.step(stash, [4, 0, 0], [18, 16, 16], 2, live=2, tag=64.0)
        self.assertTrue(torch.equal(stash.read(0, 16, 18), before))
        self.assertEqual(stash.read(4, 16, 20)[:, 0, 0].float().tolist(), [16.0, 17.0, 82.0, 83.0])

    def test_a_request_without_a_lane_writes_to_the_dump(self):
        stash = self.make()
        stash.open(2, 8)
        self.step(stash, [2, 5], [8, 8], 2)
        self.assertEqual(stash.read(2, 8, 10)[:, 0, 0].float().tolist(), [8.0, 9.0])
        self.assertEqual(int(stash.lane_of_slot[5]), 0)

    def test_lanes_are_returned(self):
        stash = self.make(lanes=2)
        stash.open(0, 4)
        stash.open(1, 4)
        self.assertEqual(stash.free, [])
        self.assertEqual(stash.close(0)[1], 4)
        self.assertIsNone(stash.close(0))
        stash.open(5, 9)
        self.assertEqual(stash.pending[5][1], 9)
        self.assertEqual(int(stash.lane_of_slot[0]), 0)
        stash.open(5, 20)  # an open request keeps its first position
        self.assertEqual(stash.pending[5][1], 9)


if __name__ == "__main__":
    if "--device" in sys.argv:
        at = sys.argv.index("--device")
        DEVICE = sys.argv[at + 1]
        del sys.argv[at : at + 2]
    unittest.main()
