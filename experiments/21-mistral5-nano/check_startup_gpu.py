"""Run the port's startup check (resolve_fused_block_ops) the way the loader does:
under the device context and the BF16 default dtype, with the checkpoint's config.
A boot fails inside this check when a draw or a constant lands on the wrong device;
this takes seconds instead of a server boot.

Usage: python -I check_startup_gpu.py <tree>/python <model dir>
"""

import json
import logging
import sys

import torch

tree, model_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, tree)
logging.basicConfig(level=logging.INFO, format="%(message)s")

from sglang.srt.configs.mistral_large_5 import (  # noqa: E402
    MistralLarge5TextConfig,
    _text_config_dict,
)
from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402

with open(model_dir + "/params.json") as handle:
    params = json.load(handle)
config = MistralLarge5TextConfig(**_text_config_dict(params))
torch.set_default_dtype(torch.bfloat16)
with torch.device("cuda:0"):
    ns.resolve_fused_block_ops(config)
state = {k: v for k, v in ns._FUSED_BLOCK_OPS.items()}
print("STARTUP CHECK", state)
print("STARTUP CHECK", "PASS" if state.get("read_matrix") else "FAIL (matrix read not enabled)")
