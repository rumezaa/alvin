"""Run one digit through the chip (layer_unit, in simulation).

Used by python/demo_server.py. Reads 64 pixels (0..16) from the JSON file named
by DIGIT_IN, runs both layers on the chip, and writes the result to DIGIT_OUT:
    {"scores": [10 ints], "pred": int, "golden_pred": int, "match": bool, "cycles": int}

By hand, from the tests folder:
    DIGIT_IN=in.json DIGIT_OUT=out.json make digit
"""

import json
import os
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge
from cocotb.utils import get_sim_time
from quantize import golden_forward
from run_net import WEIGHTS, get_n, reset, run_layer


@cocotb.test()
async def run_digit(dut):
    n = get_n(dut)
    pixels = np.array(json.loads(Path(os.environ["DIGIT_IN"]).read_text()), dtype=np.int64)
    assert pixels.shape == (64,), f"expected 64 pixels, got {pixels.shape}"
    assert pixels.min() >= 0 and pixels.max() <= 16, "pixels must be 0..16"

    d = np.load(WEIGHTS)
    W1q = d["W1q"].astype(np.int64)
    W2q = d["W2q"].astype(np.int64)
    shift1 = int(d["shift1"])

    await reset(dut)
    t0 = get_sim_time("ns")

    # one real digit in row 0, the other rows are all-zero digits
    A = np.zeros((n, 64), dtype=np.int64)
    A[0] = pixels
    h = await run_layer(dut, A, W1q, shift1, use_relu=True)
    scores = (await run_layer(dut, h, W2q, 0, use_relu=False))[0]
    await RisingEdge(dut.clk)
    cycles = int((get_sim_time("ns") - t0) // 10)

    _, g_scores, g_pred = golden_forward(pixels[None, :], W1q, W2q, shift1)
    result = {
        "scores": [int(s) for s in scores],
        "pred": int(np.argmax(scores)),
        "golden_pred": int(g_pred[0]),
        "match": bool(np.array_equal(scores, g_scores[0])),
        "cycles": cycles,
    }
    Path(os.environ["DIGIT_OUT"]).write_text(json.dumps(result))
    dut._log.info(f"chip says {result['pred']} (golden {result['golden_pred']})")
