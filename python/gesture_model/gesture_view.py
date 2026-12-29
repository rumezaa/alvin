"""Look at the gesture data: print the numbers and plot every gesture.

Run from the repo root:
    python python/gesture_model/gesture_view.py          one example per gesture
    python python/gesture_model/gesture_view.py 7        a few examples of gesture 7

Saves the picture to python/gesture_model/gestures.png and opens a window with it.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from gesture_data import GESTURES, load

d = load()
X, y = d["X_train"], d["y_train"]
t = np.arange(X.shape[2])

# ---------------------------------------------------------------- numbers

print(f"X_train {X.shape}  = (gestures, axes x/y/z, time steps)")
print(f"X_test  {d['X_test'].shape}\n")
print("label  name         train  test")
for c, name in enumerate(GESTURES):
    print(f"  {c}    {name:12s} {np.sum(y == c):5d} {np.sum(d['y_test'] == c):5d}")

first = X[0]
print(f"\nfirst training gesture: label {y[0]} ({GESTURES[y[0]]}), first 10 of {X.shape[2]} time steps")
print("  t       x       y       z")
for i in range(10):
    print(f"{i:3d} {first[0, i]:7.3f} {first[1, i]:7.3f} {first[2, i]:7.3f}")


# ---------------------------------------------------------------- pictures


def path(g):
    """Rough hand path from acceleration: integrate twice, removing drift each time.
    Only the shape means something; the size and exact direction don't."""
    v = np.cumsum(g - g.mean(1, keepdims=True), 1)
    v -= v[:, :1] + (v[:, -1:] - v[:, :1]) * t / t[-1]
    p = np.cumsum(v, 1)
    return p - p.mean(1, keepdims=True)


def draw(ax_sig, ax_path, g, title):
    for a, (colour, name) in enumerate(zip(["tab:red", "tab:green", "tab:blue"], "xyz")):
        ax_sig.plot(t, g[a], colour, lw=1, label=name)
    ax_sig.set_title(title, fontsize=10)
    ax_sig.set_xlabel("time step")
    p = path(g)
    ax_path.plot(p[0], p[1], "k", lw=1.5)
    ax_path.plot(p[0, 0], p[1, 0], "o", color="tab:green", label="start")
    ax_path.plot(p[0, -1], p[1, -1], "s", color="tab:red", label="end")
    ax_path.set_aspect("equal", "datalim")
    ax_path.set_xticks([]), ax_path.set_yticks([])
    ax_path.set_title("rough path (x vs y)", fontsize=9)


if len(sys.argv) > 1:
    c = int(sys.argv[1])
    picks = np.flatnonzero(y == c)[:6]
    titles = [f"{GESTURES[c]} #{k}" for k in range(len(picks))]
else:
    picks = [np.flatnonzero(y == c)[0] for c in range(8)]
    titles = [f"{c}: {GESTURES[c]}" for c in range(8)]

cols = len(picks)
fig, ax = plt.subplots(2, cols, figsize=(2.6 * cols, 5.2), gridspec_kw={"height_ratios": [1.2, 1]})
for k, i in enumerate(picks):
    draw(ax[0, k], ax[1, k], X[i], titles[k])
ax[0, 0].legend(fontsize=8, loc="upper left")
ax[1, 0].legend(fontsize=8, loc="lower left")
fig.tight_layout()

out = __file__.replace("gesture_view.py", "gestures.png")
fig.savefig(out, dpi=110)
print(f"\nsaved {out}")
plt.show()
