"""Run the int8 gesture CNN on the chip (layer_unit, in simulation).

Run from the tests folder, after `python gesture_quantize.py` in python/gesture_model:
    make gesture                         first 40 test gestures (about 15 s)
    NUM_GESTURES=200 make gesture        about 1 minute
    NUM_GESTURES=3582 make gesture       all of them (about 18 minutes)

Python only reshapes data (im2col, max-pool, flatten). The chip does every multiply-add
and every relu_quant. Each layer's output must equal the golden model's, number for number.

For one gesture x (3, 315):
    conv1 on chip:  im2col(x) (156, 15) @ W1 (15, 8), 4 positions per group -> relu_quant
                    -> (8, 156) -> maxpool -> h1 (8, 78)
    conv2 on chip:  im2col(h1) (37, 40) @ W2 (40, 8) ... -> h2 (8, 18)
    fc on chip:     h2 flattened (144,) @ Wf (144, 8), raw sums -> 8 scores
"""

import json
import os
from pathlib import Path

import cocotb
import numpy as np
from cocotb.utils import get_sim_time
from gesture_model.gesture_data import GESTURES, load
from gesture_model.gesture_quantize import (
    conv_acc,
    golden_forward,
    im2col,
    maxpool,
    quantize_inputs,
    relu_quant,
)
from run_net import get_n, reset, run_layer

WEIGHTS = (
    Path(__file__).resolve().parent.parent
    / "python"
    / "gesture_model"
    / "gesture_weights_int8.npz"
)
CYCLES_OUT = Path(__file__).resolve().parent / "sim_build" / "gesture_cycles.json"


def now_cycles():
    return get_sim_time("ns") / 10  # the clock period is 10 ns


# ---------------------------------------------------------------- layers on the chip


# One conv layer: im2col, N window positions per group (last group padded), then maxpool.
async def conv_on_chip(dut, x, Wq, shift):
    A = im2col(x)
    P, Ck = A.shape
    F, C, k = Wq.shape
    B = Wq.reshape(F, C * k).T
    n = get_n(dut)
    groups = []
    for start in range(0, len(A), n):
        group = np.array(A[start : start + n])
        real = len(group)
        group = np.pad(group, ((0, n - real), (0, 0)))
        q = await run_layer(dut, group, B, shift, use_relu=True)
        groups.append(q[:real])
    out = np.vstack(groups)
    return maxpool(out.T.reshape(F, P))


# The last layer: h flattened into row 0 of an N-row A, raw sums, scores are row 0.
async def fc_on_chip(dut, h, Wfq):
    n = get_n(dut)
    A = np.pad(h.reshape(1, -1), ((0, n - 1), (0, 0)))
    B = Wfq.T
    acc = await run_layer(dut, A, B, 0, use_relu=False)
    return acc[0]


@cocotb.test()
async def run_gesture(dut):
    n = get_n(dut)
    d = load()
    w = np.load(WEIGHTS)
    W1q, W2q, Wfq = (w[k].astype(np.int64) for k in ("W1q", "W2q", "Wfq"))
    shift1, shift2 = int(w["shift1"]), int(w["shift2"])
    count = int(os.environ.get("NUM_GESTURES", 40))
    X = quantize_inputs(d["X_test"][:count])
    y = d["y_test"][:count]

    await reset(dut)
    start = get_sim_time("ns")
    chip_preds = []
    layer_cycles = {"conv1": 0, "conv2": 0, "fc": 0}

    for i, x in enumerate(X):
        # the golden model, one layer at a time, to compare against
        g_h1 = maxpool(relu_quant(conv_acc(x, W1q), shift1))
        g_h2 = maxpool(relu_quant(conv_acc(g_h1, W2q), shift2))
        g_scores = golden_forward(x, W1q, W2q, Wfq, shift1, shift2)

        # the same three layers on the chip, each must match exactly
        t0 = now_cycles()
        h1 = await conv_on_chip(dut, x, W1q, shift1)
        t1 = now_cycles()
        assert np.array_equal(
            h1, g_h1
        ), f"conv1 mismatch on gesture {i} ({GESTURES[y[i]]})"

        h2 = await conv_on_chip(dut, h1, W2q, shift2)
        t2 = now_cycles()
        assert np.array_equal(
            h2, g_h2
        ), f"conv2 mismatch on gesture {i} ({GESTURES[y[i]]})"

        scores = await fc_on_chip(dut, h2, Wfq)
        t3 = now_cycles()
        assert np.array_equal(
            scores, g_scores
        ), f"fc mismatch on gesture {i} ({GESTURES[y[i]]})"

        chip_preds.append(np.argmax(scores))
        layer_cycles["conv1"] += t1 - t0
        layer_cycles["conv2"] += t2 - t1
        layer_cycles["fc"] += t3 - t2

        if (i + 1) % 10 == 0:
            dut._log.info(f"{i + 1} / {count} gestures done")

    cycles = (get_sim_time("ns") - start) / 10 / count
    acc = 100 * np.mean(np.array(chip_preds) == y)
    dut._log.info(f"chip matches golden on all {count} gestures, accuracy {acc:.2f}%")
    dut._log.info(f"about {cycles:.0f} clock cycles per gesture")

    # measured cycles per layer, for gesture_measure.py (M4) to check its formulas against
    per_layer = {name: c / count for name, c in layer_cycles.items()}
    dut._log.info(f"cycles per layer: {per_layer}")
    CYCLES_OUT.write_text(json.dumps(per_layer, indent=2))
