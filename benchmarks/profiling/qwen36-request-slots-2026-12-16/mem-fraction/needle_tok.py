"""Count the needle probe's prompt in tokens on the CPU: needle_tok.py <model dir> <lengths, comma separated>.
The probe's --lengths value is not linear in tokens; this is how the 258K run's length was chosen."""
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("nh", str(Path(__file__).resolve().parents[4] / "scripts/eval/needle_haystack_probe.py"))
nh = importlib.util.module_from_spec(spec); spec.loader.exec_module(nh)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=False)
hay = (Path(__file__).resolve().parents[4] / "benchmarks/quality/haystack-platypus.txt").read_text()
print("haystack chars", len(hay))
for L in [int(x) for x in sys.argv[2].split(",")]:
    p = nh.build_prompt(L, 0.1, hay, 3.3)
    msgs = [{"role": "user", "content": p}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    n = len(ids["input_ids"]) if isinstance(ids, dict) or hasattr(ids, "keys") else len(ids)
    print(L, "chars", len(p), "tokens", n)
