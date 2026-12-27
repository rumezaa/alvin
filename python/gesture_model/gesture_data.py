"""
gestures.npz holds:
    X_train (896, 3, 315) float32    y_train (896,)  0..7
    X_test  (3582, 3, 315) float32   y_test  (3582,) 0..7
Every axis of every gesture is z-normalised (mean 0, std 1), so values sit roughly in -4..4.
"""

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "aeon"
OUT = ROOT / "data" / "gestures.npz"
LENGTH = 315

# Names for labels 0..7. The dataset only ships numbers, so these come from rebuilding
# the hand path (integrating the acceleration twice) for each label, see gesture_view.py.
# Directions are in the Wii remote's own x/y axes, so "left" could really be "right".
GESTURES = [
    "zigzag",      # 0: mostly vertical path that bends sideways
    "square",      # 1: closed path with corners
    "line_left",   # 2: straight move along -x
    "line_right",  # 3: straight move along +x
    "line_up",     # 4: straight move along +y
    "line_down",   # 5: straight move along -y
    "circle_ccw",  # 6: circle, counterclockwise
    "circle_cw",   # 7: circle, clockwise
]


def download():
    if "SSL_CERT_FILE" not in os.environ:
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
    from aeon.datasets import load_classification

    out = {}
    for split in ("train", "test"):
        X, y = load_classification(
            "UWaveGestureLibraryAll", split=split, extract_path=CACHE
        )
        out[f"X_{split}"] = X.reshape(-1, 3, LENGTH).astype(np.float32)
        out[f"y_{split}"] = y.astype(float).astype(np.int64) - 1
    return out


def load():
    d = np.load(OUT)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    out = download()
    for split in ("train", "test"):
        X, y = out[f"X_{split}"], out[f"y_{split}"]
        print(f"{split}: X {X.shape}, per gesture: {np.bincount(y).tolist()}")
    np.savez_compressed(OUT, **out)
    print(f"saved {OUT.relative_to(ROOT)}")
