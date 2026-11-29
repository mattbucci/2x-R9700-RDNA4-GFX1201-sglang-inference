"""Offline check of CostAwareStepSlot on synthetic acceptance streams (per-position acceptance probabilities)."""
import random, sys
sys.path.insert(0, "/data/sgl-dev-ink/python")
from sglang.srt.speculative.adaptive_spec_params import CostAwareStepSlot
random.seed(0)
cfg = {"candidate_steps": [2, 3, 5, 7], "policy": "cost", "row_cost": 0.05}
def stream(probs, steps):
    a = 0
    while a < steps and random.random() < probs[min(a, len(probs) - 1)]:
        a += 1
    return a
def run(name, phases):
    slot = CostAwareStepSlot(initial_steps=7, cfg=cfg); path = []
    for probs, n in phases:
        for _ in range(n):
            slot.update([stream(probs, slot.current_steps)])
            path.append(slot.current_steps)
    tail = path[-40:]
    print(f"{name:30} final steps {slot.current_steps}  last-40 mean {sum(tail)/len(tail):.1f}  switches {sum(1 for x, y in zip(path, path[1:]) if x != y)}")
    return path
essay = [0.45, 0.35, 0.3]          # E[tokens at 8] ~ 1.6-1.9
canon = [0.85, 0.7, 0.6, 0.5, 0.45] # ~3
code = [0.95, 0.9, 0.88, 0.85, 0.8] # ~5
run("essay", [(essay, 200)])
run("canon", [(canon, 200)])
run("code", [(code, 200)])
p = run("essay then code", [(essay, 150), (code, 150)])
print("  steps 20 verifies after the switch:", p[150:190:5])
run("code then essay", [(code, 150), (essay, 150)])
# expected-tokens table for the canon stream at full width, for reference
slot = CostAwareStepSlot(initial_steps=7, cfg=cfg)
for _ in range(400): slot.update([stream(canon, 7)])
print("canon scores:", {s: round(slot.score(s), 3) for s in cfg["candidate_steps"]}, "E:", {s: round(slot.expected_tokens(s), 2) for s in cfg["candidate_steps"]})
