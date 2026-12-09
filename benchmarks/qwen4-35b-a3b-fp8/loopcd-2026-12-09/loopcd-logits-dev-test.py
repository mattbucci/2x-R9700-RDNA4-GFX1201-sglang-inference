#!/usr/bin/env python3
"""CPU contract of LoopCD on the looped Qwen4-35B-A3B (models/qwen4_exp_loop.py): the reference coda's layer
bookkeeping, the order of the layer visits, the per-row hidden contrast and the logit guide's wiring.

    python scripts/test/test_qwen4_loopcd.py            # SGLANG_DIR selects the tree (default /data/sgl-v100)

The module under test imports torch alone at import time, so it is loaded by path: no server, no GPU. The SGLang
modules it imports lazily are stubbed here; the guide's formula and the thinking flags themselves are covered by
test_inkling2_loopcd.py (the Qwen4 guide calls the same functions).
"""

import importlib.util
import os
import pathlib
import sys
import types
import unittest

import torch

TREE = pathlib.Path(os.environ.get("SGLANG_DIR", "/data/sgl-v100"))
MODELS = TREE / "python/sglang/srt/models"
ENV = "SGLANG_RDNA4_QWEN4_LOOP_"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


loop = load("qwen4_exp_loop", MODELS / "qwen4_exp_loop.py")
inkling_cd = load("inkling2_loopcd_for_qwen4", MODELS / "inkling_common/inkling2_loopcd.py")


class Pools:
    """Stand-ins for the request-to-token table and the KV pool the thinking flags read."""

    req_to_token = torch.zeros(8, 64, dtype=torch.int32)
    size = 512


def install_stubs():
    """The modules qwen4_exp_loop imports inside its functions."""
    calls = []

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    for pkg in (
        "sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.models", "sglang.srt.models.inkling_common",
        "sglang.srt.model_executor", "sglang.srt.layers.layer_boundary", "sglang.srt.layers.layer_boundary.residual",
    ):
        mod(pkg)
    tail = mod("sglang.srt.layers.lm_head_int8_tail", ACTIVE=None)
    sys.modules["sglang.srt.layers"].lm_head_int8_tail = tail

    class LogitsMetadata:
        @staticmethod
        def from_forward_batch(forward_batch):
            return "meta"

    mod("sglang.srt.layers.logits_processor", LogitsMetadata=LogitsMetadata)
    sys.modules["sglang.srt.models.inkling_common.inkling2_loopcd"] = inkling_cd
    mod(
        "sglang.srt.model_executor.forward_context",
        get_req_to_token_pool=lambda: Pools,
        get_token_to_kv_pool=lambda: Pools,
    )

    def fold(x, forward_batch):
        calls.append(("fold",))
        return x

    def set_written(x, forward_batch):
        calls.append(("set_written", x))
        forward_batch.bound = x
        return x

    batch = mod("sglang.srt.layers.layer_boundary.residual.batch", fold=fold, set_written=set_written)
    sys.modules["sglang.srt.layers.layer_boundary.residual"].batch = batch
    return calls


CALLS = install_stubs()


class Mode:
    def __init__(self, kind):
        self.kind, self.name = kind, kind.upper()

    def is_decode(self):
        return self.kind == "decode"

    def is_target_verify(self):
        return self.kind == "verify"

    def is_extend(self):
        return self.kind in ("extend", "verify")


class Batch:
    def __init__(self, kind, slots, lens=None, params=None):
        self.forward_mode = Mode(kind)
        self.req_pool_indices = torch.tensor(slots)
        self.extend_seq_lens = lens
        self.sampling_info = types.SimpleNamespace(request_custom_params=params)


def with_env(**kv):
    def deco(fn):
        def wrapped(self):
            old = {k: os.environ.get(ENV + k) for k in kv}
            os.environ.update({ENV + k: v for k, v in kv.items()})
            try:
                return fn(self)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(ENV + k, None)
                    else:
                        os.environ[ENV + k] = v
        return wrapped
    return deco


def stock_types():
    return ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10


def text_config():
    return types.SimpleNamespace(num_hidden_layers=40, hidden_size=2048, hc_count=4, layer_types=stock_types())


class LayerIdTest(unittest.TestCase):
    def test_virtual_ids_cover_the_tail_of_the_stack_once(self):
        for t in (2, 3, 4):
            for ref in (False, True):
                pairs = loop.virtual_pairs(t - 1, ref)
                ids = [v for v, _ in pairs]
                self.assertEqual(ids, list(range(40, loop.total_layers(t, ref))))
                for vid, sid in pairs:
                    self.assertEqual(loop.source_layer(vid, t), sid)
                    self.assertIn(vid, loop._virtual_ids_of(sid, t - 1, ref))

    def test_the_reference_coda_follows_the_extra_passes(self):
        self.assertEqual(loop.total_layers(2, True), 68)
        self.assertEqual([loop.ref_id(2, j) for j in (0, 11)], [56, 67])
        self.assertEqual([loop.ref_id(3, j) for j in (0, 11)], [72, 83])
        self.assertEqual(loop.source_layer(56, 2), 28)
        self.assertEqual(loop.source_layer(67, 2), 39)
        self.assertEqual(loop.source_layer(56, 3), 12)  # at T=3 id 56 is still a core repeat
        self.assertEqual(loop._virtual_ids_of(30, 1, False), [])
        self.assertEqual(loop._virtual_ids_of(11, 2, True), [])

    @with_env(PASSES="2", CD_MODE="logits")
    def test_config_grows_core_and_coda_types(self):
        cfg = text_config()
        loop.extend_text_config(cfg)
        self.assertTrue(loop.config_ref(cfg))
        self.assertEqual(cfg.num_hidden_layers, 68)
        self.assertEqual(len(cfg.layer_types), 68)
        for vid, sid in loop.virtual_pairs(1, True):
            self.assertEqual(cfg.layer_types[vid], cfg.layer_types[sid])
        # A second instantiation must not extend it again.
        loop.extend_text_config(cfg)
        self.assertEqual(cfg.num_hidden_layers, 68)

    @with_env(PASSES="3")
    def test_hidden_mode_keeps_the_layout_of_the_plain_loop(self):
        cfg = text_config()
        loop.extend_text_config(cfg)
        self.assertFalse(loop.config_ref(cfg))
        self.assertEqual(cfg.num_hidden_layers, 72)

    @with_env(PASSES="2", CD_MODE="logit")
    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            loop.extend_text_config(text_config())

    def test_weights_expand_to_their_virtual_layers(self):
        names = [
            "model.language_model.layers.12.linear_attn.in_proj_qkvz.weight",
            "model.language_model.layers.27.self_attn.q_proj.weight",
            "model.language_model.layers.12.mlp.experts.gate_up_proj",
            "model.language_model.layers.30.linear_attn.out_proj.weight",
            "model.language_model.layers.39.attn_hyper_connection.hc_norm.weight",
            "model.language_model.layers.3.linear_attn.out_proj.weight",
            "model.visual.blocks.12.attn.qkv.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
        ]
        out = [n for n, _ in loop.expand_weights(((n, None) for n in names), 1, True)]
        self.assertEqual(
            sorted(set(out) - set(names)),
            sorted([
                "model.language_model.layers.40.linear_attn.in_proj_qkvz.weight",
                "model.language_model.layers.55.self_attn.q_proj.weight",
                "model.language_model.layers.58.linear_attn.out_proj.weight",
            ]),
        )
        plain = [n for n, _ in loop.expand_weights(((n, None) for n in names), 2, False)]
        self.assertEqual(len(plain), len(names) + 4)
        self.assertNotIn("model.language_model.layers.58.linear_attn.out_proj.weight", plain)

    def test_quantization_exclusions_follow(self):
        q = types.SimpleNamespace(ignored_layers=[
            "model.language_model.layers.12.linear_attn.in_proj_qkvz",
            "model.language_model.layers.28.linear_attn.in_proj_qkvz",
            "model.language_model.layers.5.linear_attn.in_proj_qkvz",
            "model.visual.blocks.12.attn",
        ])
        self.assertEqual(loop.extend_quant_ignores(q, 1, True), 2)
        self.assertIn("model.language_model.layers.40.linear_attn.in_proj_qkvz", q.ignored_layers)
        self.assertIn("model.language_model.layers.56.linear_attn.in_proj_qkvz", q.ignored_layers)
        self.assertEqual(loop.extend_quant_ignores(q, 1, True), 0)


class RowLayoutTest(unittest.TestCase):
    def test_decode_verify_and_prefill(self):
        slots, first, sampled = loop.row_layout(Batch("decode", [5, 2, 7]), 3)
        self.assertEqual((slots.tolist(), first.tolist(), sampled), ([5, 2, 7], [0, 1, 2], None))
        slots, first, sampled = loop.row_layout(Batch("verify", [5, 2]), 8)
        self.assertEqual((slots.tolist(), first.tolist(), sampled), ([5] * 4 + [2] * 4, [0] * 4 + [4] * 4, None))
        slots, first, sampled = loop.row_layout(Batch("extend", [3, 1], lens=[2, 3]), 5)
        self.assertEqual((slots.tolist(), first.tolist(), sampled.tolist()), ([3, 3, 1, 1, 1], [0, 0, 2, 2, 2], [1, 4]))
        self.assertIsNone(loop.row_layout(Batch("idle", [0]), 1))


def adapters(ref_coda=False, **attrs):
    ad = loop.LoopAdapters(extra=1, ref_coda=ref_coda)
    ad.loaded = True
    ad.__dict__.update(attrs)
    if ref_coda:
        ad.strength = torch.full((loop._STRENGTH_SLOTS,), ad.cd_omega, dtype=torch.float32)
    return ad


class HiddenContrastTest(unittest.TestCase):
    def streams(self, rows, seed):
        g = torch.Generator().manual_seed(seed)
        return (torch.randn(rows, loop.STREAM, generator=g) * 12.0).bfloat16()

    def test_rows_of_weight_zero_pass_bit_for_bit(self):
        for mode in ("per_stream", "global"):
            ad = adapters(cd_omega=0.15, cd_rms_mode=mode)
            last, ref = self.streams(6, 1), self.streams(6, 2)
            uniform = ad.contrast(last, ref)
            self.assertFalse(torch.equal(uniform, last))
            ad.row_weight = torch.tensor([0.15, 0.0, 0.15, 0.0, 0.0, 0.15])
            got = ad.contrast(last, ref)
            for r, w in enumerate(ad.row_weight.tolist()):
                self.assertTrue(torch.equal(got[r], uniform[r] if w else last[r]), (mode, r))

    def test_row_chunks_carry_their_weights(self):
        ad = adapters(cd_omega=0.25, row_chunk=4)
        last, ref = self.streams(11, 3), self.streams(11, 4)
        weight = torch.tensor([0.25, 0.0] * 5 + [0.25])
        ad.row_weight = weight
        got = ad.contrast(last, ref)
        ad.row_chunk = 64
        self.assertTrue(torch.equal(got, ad.contrast(last, ref)))

    def test_logit_mode_leaves_the_hidden_state_alone(self):
        ad = adapters(ref_coda=True, cd_omega=0.5)
        self.assertFalse(ad.cd_hidden)
        last = self.streams(3, 5)
        self.assertIs(ad.contrast(last, self.streams(3, 6)), last)

    def test_thinking_rows_get_weight_zero(self):
        ad = adapters(cd_omega=0.15, guide_thinking=False)
        Pools.req_to_token = torch.arange(8 * 64, dtype=torch.int32).view(8, 64) % 500 + 1
        # One request, a prefill of 6 rows: text, <think>, two thinking rows, </think>, text.
        ids = torch.tensor([17, loop.THINK_TOKEN, 5, 6, loop.THINK_TOKEN + 1, 9])
        ad.prepare_rows(ids, torch.arange(6), Batch("extend", [2], lens=[6]))
        self.assertEqual((ad.row_weight > 0).tolist(), [True, False, False, False, True, True])
        self.assertAlmostEqual(ad.row_weight.max().item(), 0.15, places=6)
        # The decode row behind it inherits "not thinking"; a decode row after <think> is thinking.
        ad.prepare_rows(torch.tensor([11]), torch.tensor([6]), Batch("decode", [2]))
        self.assertEqual((ad.row_weight > 0).tolist(), [True])
        ad.prepare_rows(torch.tensor([loop.THINK_TOKEN]), torch.tensor([7]), Batch("decode", [2]))
        ad.prepare_rows(torch.tensor([12]), torch.tensor([8]), Batch("decode", [2]))
        self.assertEqual(ad.row_weight.tolist(), [0.0])
        # Every row guided: no per-row weight at all.
        ad.guide_thinking = True
        ad.prepare_rows(torch.tensor([12]), torch.tensor([9]), Batch("decode", [2]))
        self.assertIsNone(ad.row_weight)


VOCAB = loop.FIRST_CONTROL_TOKEN + 33


class Owner:
    """Holds the head the guide reads: logits = hidden @ W^T (FP32)."""

    def __init__(self, hidden=16, seed=0, dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(VOCAB, hidden, generator=g) * 0.6
        self.lm_head = "head"
        self.logits_processor = self
        self.dtype = dtype
        self.calls = 0

    def _get_logits(self, hidden, lm_head, meta, use_logits_buffer=True):
        assert lm_head == "head" and meta == "meta" and use_logits_buffer is False
        self.calls += 1
        return (hidden.float() @ self.w.t()).to(self.dtype)


def formula(final, ref, strength):
    p = torch.softmax(final.double(), -1).topk(2, -1).values
    w = strength * (1.0 - (p[:, :1] - p[:, 1:]))
    return final.double() + w * (final.double() - ref.double())


class GuideTest(unittest.TestCase):
    def setUp(self):
        self.owner = Owner()
        g = torch.Generator().manual_seed(7)
        self.h_final = torch.randn(5, 16, generator=g)
        self.h_ref = torch.randn(5, 16, generator=g)

    def out(self, hidden, dtype=torch.float32):
        return types.SimpleNamespace(next_token_logits=(hidden @ self.owner.w.t()).to(dtype))

    def test_decode_rows_match_the_formula(self):
        ad = adapters(ref_coda=True, cd_omega=0.5)
        out = self.out(self.h_final)
        final = out.next_token_logits.clone()
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), Batch("decode", [0, 1, 2, 3, 4]))
        want = formula(final, self.h_ref @ self.owner.w.t(), 0.5)
        self.assertLess((out.next_token_logits.double() - want).abs().max().item(), 1e-3)
        self.assertIsNone(ad.reference)

    def test_prefill_guides_each_request_last_row(self):
        ad = adapters(ref_coda=True, cd_omega=0.5)
        out = self.out(self.h_final[[1, 4]])
        final = out.next_token_logits.clone()
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), Batch("extend", [3, 6], lens=[2, 3]))
        want = formula(final, self.h_ref[[1, 4]] @ self.owner.w.t(), 0.5)
        self.assertLess((out.next_token_logits.double() - want).abs().max().item(), 1e-3)

    def test_strength_zero_serves_the_loop_logits(self):
        ad = adapters(ref_coda=True, cd_omega=0.0)
        out = self.out(self.h_final)
        final = out.next_token_logits.clone()
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), Batch("decode", [0, 1, 2, 3, 4]))
        self.assertLess((out.next_token_logits - final).abs().max().item(), 1e-5)

    def test_a_request_sets_its_own_strength(self):
        ad = adapters(ref_coda=True, cd_omega=0.5)
        prefill = Batch("extend", [3, 6], lens=[2, 3], params=[{"loopcd_strength": 0}, {"loopcd_strength": "9"}])
        out = self.out(self.h_final[[1, 4]])
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), prefill)
        self.assertEqual((ad.strength[3].item(), ad.strength[6].item(), ad.strength[0].item()), (0.0, 4.0, 0.5))
        # Decode rows read the table by slot: slot 3 stays unguided, slot 0 takes the server strength.
        out = self.out(self.h_final[:2])
        final = out.next_token_logits.clone()
        ad.reference = self.h_ref[:2].clone()
        ad.guide(self.owner, out, torch.arange(2), torch.arange(2), Batch("decode", [3, 0]))
        want = formula(final[1:], self.h_ref[1:2] @ self.owner.w.t(), 0.5)
        self.assertLess((out.next_token_logits[0] - final[0]).abs().max().item(), 1e-5)
        self.assertLess((out.next_token_logits[1:].double() - want).abs().max().item(), 1e-3)
        # The next request on the slot without the parameter returns to the server strength.
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, self.out(self.h_final[[1, 4]]), torch.arange(5), torch.arange(5),
                 Batch("extend", [3, 6], lens=[2, 3], params=[None, {"loopcd_strength": "x"}]))
        self.assertEqual((ad.strength[3].item(), ad.strength[6].item()), (0.5, 0.5))

    def test_debug_serves_the_first_pass(self):
        ad = adapters(ref_coda=True, cd_omega=0.5, cd_debug="reference")
        out = self.out(self.h_final)
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), Batch("decode", [0, 1, 2, 3, 4]))
        self.assertTrue(torch.equal(out.next_token_logits, self.h_ref @ self.owner.w.t()))

    def test_half_precision_logits_are_written_back(self):
        ad = adapters(ref_coda=True, cd_omega=0.5)
        self.owner.dtype = torch.bfloat16
        out = self.out(self.h_final, torch.bfloat16)
        final = out.next_token_logits.clone()
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), Batch("decode", [0, 1, 2, 3, 4]))
        self.assertEqual(out.next_token_logits.dtype, torch.bfloat16)
        want = formula(final.float(), (self.h_ref @ self.owner.w.t()).bfloat16().float(), 0.5)
        self.assertLess((out.next_token_logits.double() - want).abs().max().item(), 0.3)
        self.assertFalse(torch.equal(out.next_token_logits, final))

    def test_thinking_rows_keep_the_loop_logits(self):
        ad = adapters(ref_coda=True, cd_omega=0.5, guide_thinking=False)
        Pools.req_to_token = torch.arange(8 * 64, dtype=torch.int32).view(8, 64) % 500 + 1
        ids = torch.tensor([loop.THINK_TOKEN, 5, loop.THINK_TOKEN + 1, 9, 10])
        batch = Batch("verify", [1], lens=None)
        out = self.out(self.h_final)
        final = out.next_token_logits.clone()
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, ids, torch.arange(5), batch)
        got = out.next_token_logits
        self.assertTrue(torch.equal(got[:2], final[:2]))
        self.assertFalse(torch.equal(got[2:], final[2:]))
        # Guided rows keep the control tokens' probabilities.
        f = loop.FIRST_CONTROL_TOKEN
        self.assertLess(
            (torch.log_softmax(got[2:], -1)[:, f:] - torch.log_softmax(final[2:], -1)[:, f:]).abs().max().item(), 1e-3
        )

    def test_a_forward_without_matching_rows_is_served_unguided(self):
        ad = adapters(ref_coda=True, cd_omega=0.5)
        out = self.out(self.h_final[:3])
        final = out.next_token_logits.clone()
        ad.reference = self.h_ref.clone()
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), Batch("decode", [0, 1, 2, 3, 4]))
        self.assertTrue(torch.equal(out.next_token_logits, final))
        ad.reference = None
        ad.guide(self.owner, out, torch.arange(5), torch.arange(5), Batch("decode", [0, 1, 2, 3, 4]))
        self.assertTrue(torch.equal(out.next_token_logits, final))


class RunOrderTest(unittest.TestCase):
    """The layer visits of one forward: anchor_only / skip_passes need no adapter weights."""

    def visit(self, ref_coda, debug="anchor_only", cd_omega=0.0):
        ad = adapters(ref_coda=ref_coda, debug=debug, cd_omega=cd_omega)
        ad._capture_checked = True
        model = types.SimpleNamespace(qwen4_loop=ad, layers=[None] * loop.total_layers(2, ref_coda))
        batch = types.SimpleNamespace(bound=None)
        visits, finished = [], []

        def step(idx, x, norm, consumer):
            self.assertIs(batch.bound if batch.bound is not None else x, x)
            visits.append((idx, consumer, norm))
            batch.bound = None
            return x + 1.0, f"norm-of-{idx}"

        def finish(x, norm):
            finished.append((x.clone(), norm))
            return x * 2.0

        x0 = torch.zeros(2, loop.STREAM, dtype=torch.bfloat16)
        out, norm = loop.run(model, x0, batch, step, finish=finish)
        return ad, visits, finished, out, norm

    def test_reference_visits_sit_between_the_first_pass_and_the_extra_passes(self):
        ad, visits, finished, out, norm = self.visit(True)
        order = [i for i, _, _ in visits]
        self.assertEqual(order, list(range(0, 28)) + list(range(56, 68)) + list(range(40, 56)) + list(range(28, 40)))
        by = {i: (consumer, norm_in) for i, consumer, norm_in in visits}
        self.assertEqual(by[27][0], None)
        self.assertEqual(by[56], (57, None))  # the reference coda starts without a prepared norm
        self.assertEqual(by[67][0], "mix")
        self.assertEqual(by[40][1], None)
        self.assertEqual(by[55][0], 28)  # the last pass hands its norm to layer 28
        self.assertEqual(by[28][1], "norm-of-55")
        self.assertEqual(by[39][0], "mix")
        # The reference is the terminal mix of the coda run on the first pass's exit (28 steps + 12 steps).
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0][1], "norm-of-67")
        self.assertTrue(torch.equal(finished[0][0], torch.full_like(finished[0][0], 40.0)))
        self.assertTrue(torch.equal(ad.reference, torch.full_like(ad.reference, 80.0)))
        self.assertEqual(norm, "norm-of-39")

    def test_skip_passes_still_runs_the_reference(self):
        ad, visits, finished, out, norm = self.visit(True, debug="skip_passes")
        self.assertEqual([i for i, _, _ in visits], list(range(0, 28)) + list(range(56, 68)) + list(range(28, 40)))
        self.assertEqual({i: n for i, _, n in visits}[28], None)
        self.assertTrue(torch.equal(out, torch.full_like(out, 40.0)))
        self.assertIsNotNone(ad.reference)

    def test_the_plain_loop_is_unchanged(self):
        ad, visits, finished, out, norm = self.visit(False)
        self.assertEqual([i for i, _, _ in visits], list(range(0, 28)) + list(range(40, 56)) + list(range(28, 40)))
        self.assertEqual(finished, [])
        self.assertIsNone(ad.reference)

    def test_logit_mode_without_the_terminal_mix_is_refused(self):
        ad = adapters(ref_coda=True, debug="anchor_only")
        ad._capture_checked = True
        model = types.SimpleNamespace(qwen4_loop=ad, layers=[None] * 68)
        with self.assertRaises(RuntimeError):
            loop.run(model, torch.zeros(1, loop.STREAM), types.SimpleNamespace(bound=None),
                     lambda idx, x, norm, consumer: (x, None))


if __name__ == "__main__":
    unittest.main(verbosity=1)
