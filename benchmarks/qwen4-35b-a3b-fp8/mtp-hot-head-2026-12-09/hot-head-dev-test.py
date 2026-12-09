#!/usr/bin/env python3
"""CPU contract of the draft token map on a vocabulary-sharded lm_head (speculative/rdna4_token_map_shard.py).

    python scripts/test/test_token_map_shard.py        # SGLANG_DIR selects the tree (default /data/sgl-v100)

The module imports torch alone, so it is loaded by path: no server, no GPU.
"""

import importlib.util
import os
import pathlib
import unittest

import torch

TREE = pathlib.Path(os.environ.get("SGLANG_DIR", "/data/sgl-v100"))
PATH = TREE / "python/sglang/srt/speculative/rdna4_token_map_shard.py"
spec = importlib.util.spec_from_file_location("rdna4_token_map_shard", PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rows_of = mod.token_map_shard_rows

VOCAB, HIDDEN, TP = 64, 8, 2


def shard_map(per_rank, seed=0):
    """A map with one block of ids per shard, in shard order."""
    g = torch.Generator().manual_seed(seed)
    size = VOCAB // TP
    blocks = [torch.randperm(size, generator=g)[:per_rank] + r * size for r in range(TP)]
    return torch.cat(blocks)


class TokenMapShard(unittest.TestCase):
    def gathered(self, head, hot):
        """Draft logits as the ranks compute and gather them, and the hidden state used."""
        size = VOCAB // TP
        h = torch.randn(3, HIDDEN, generator=torch.Generator().manual_seed(1))
        parts = []
        for r in range(TP):
            local = head[r * size : (r + 1) * size]
            rows = rows_of(hot, head_rows=local.shape[0], vocab_size=VOCAB, shard_start=r * size,
                           shard_end=(r + 1) * size, tp_rank=r, tp_size=TP)
            parts.append(h @ local[rows].T)
        return torch.cat(parts, dim=-1), h

    def test_gathered_columns_follow_the_map(self):
        head = torch.randn(VOCAB, HIDDEN, generator=torch.Generator().manual_seed(2))
        hot = shard_map(10)
        logits, h = self.gathered(head, hot)
        self.assertEqual(tuple(logits.shape), (3, 20))
        # column j is the logit of token hot[j]: the worker maps a draft index with hot[index]
        self.assertTrue(torch.allclose(logits, (h @ head.T)[:, hot], atol=1e-6))
        full = (h @ head.T)
        masked = torch.full_like(full, float("-inf"))
        masked[:, hot] = full[:, hot]
        self.assertTrue(torch.equal(hot[logits.argmax(-1)], masked.argmax(-1)))

    def test_single_rank_keeps_upstream_indexing(self):
        hot = torch.tensor([5, 60, 7])
        for kw in ({"tp_size": 1, "head_rows": VOCAB}, {"tp_size": 2, "head_rows": VOCAB}):
            rows = rows_of(hot, vocab_size=VOCAB, shard_start=0, shard_end=VOCAB, tp_rank=0, **kw)
            self.assertTrue(torch.equal(rows, hot))

    def test_rejects_a_map_not_laid_out_by_shard(self):
        size = VOCAB // TP
        common = dict(head_rows=size, vocab_size=VOCAB, tp_size=TP)
        with self.assertRaisesRegex(ValueError, "not a multiple"):
            rows_of(torch.arange(7), shard_start=0, shard_end=size, tp_rank=0, **common)
        by_frequency = torch.tensor([1, 40, 2, 3])  # global ids in frequency order: block 0 holds id 40
        with self.assertRaisesRegex(ValueError, "outside the"):
            rows_of(by_frequency, shard_start=0, shard_end=size, tp_rank=0, **common)
        with self.assertRaisesRegex(ValueError, "outside the"):
            rows_of(torch.tensor([1, 2, 3, 40]), shard_start=size, shard_end=VOCAB, tp_rank=1, **common)

    def test_rows_are_local_and_in_range(self):
        size = VOCAB // TP
        hot = shard_map(16, seed=3)
        for r in range(TP):
            rows = rows_of(hot, head_rows=size, vocab_size=VOCAB, shard_start=r * size, shard_end=(r + 1) * size,
                           tp_rank=r, tp_size=TP)
            self.assertEqual(rows.numel(), 16)
            self.assertTrue(bool(((rows >= 0) & (rows < size)).all()))
            self.assertTrue(torch.equal(rows + r * size, hot[r * 16 : (r + 1) * 16]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
