"""Time what matplotlib-23913's test_warn_big_data_best_loc times: placing a 'best' legend over 1000 lines of 5000 points.
The test passes only when both placements take over a second each (two warnings)."""
import time, warnings
import numpy as np
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib import rc_context

fig, ax = plt.subplots()
fig.canvas.draw()
for idx in range(1000):
    ax.plot(np.arange(5000), label=idx)
with rc_context({"legend.loc": "best"}):
    legend = ax.legend()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    t = time.perf_counter()
    fig.draw_artist(legend)
    dt = time.perf_counter() - t
slow = [x for x in w if "can be slow" in str(x.message)]
print(f"draw_artist {dt:.3f} s, slow-legend warnings {len(slow)} (the test needs 2)")
