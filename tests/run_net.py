"""Run the whole int8 digit net on the chip (layer_unit, in simulation).

Run from the tests folder:
    make net
Quick run on fewer digits while debugging:
    NUM_DIGITS=8 make net

For every batch of N test digits:
  layer 1: X (N x 64)  @ W1q (64 x 16), relu_quant with shift1  -> h (N x 16)       N=4: 4 passes
  layer 2: h (N x 16)  @ W2q (16 x 10), raw sums                -> scores (N x 10)  N=4: 3 passes
The chip's h and scores must match golden_forward() exactly, number for number.
"""

import os
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge
from quantize import golden_forward
from sklearn.datasets import load_digits

WEIGHTS = Path(__file__).resolve().parent.parent / "python" / "weights_int8.npz"


# ---------------------------------------------------------------- chip plumbing


def get_n(dut):
    return int(dut.N.value)


def pack(values, width=8):
    mask = (1 << width) - 1
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & mask) << (k * width)
    return out


def unpack(bits, n, width):
    raw = bits.to_unsigned()
    mask, top = (1 << width) - 1, 1 << (width - 1)
    m = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            w = (raw >> ((i * n + j) * width)) & mask
            m[i, j] = w - (1 << width) if w & top else w
    return m


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.clear.value = 0
    dut.en.value = 0
    dut.a_col.value = 0
    dut.b_row.value = 0
    dut.shift.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a_vec, b_vec, clear=0):
    await FallingEdge(dut.clk)
    dut.clear.value = clear
    dut.en.value = 1
    dut.a_col.value = pack(a_vec)
    dut.b_row.value = pack(b_vec)
    await RisingEdge(dut.clk)
    await ReadOnly()


async def run_pass(dut, A, B, shift):
    """One pass through layer_unit.

    A: (N x K) inputs, B: (K x N) weights, both small ints.
    Returns (acc, q): the N x N raw sums and the N x N relu_quant results.
    """
    n = get_n(dut)
    k_len = A.shape[1]
    zeros = [0] * n
    await FallingEdge(dut.clk)
    dut.shift.value = shift
    await step(dut, zeros, zeros, clear=1)
    for t in range(k_len + 2 * (n - 1)):
        if t < k_len:
            await step(dut, A[:, t], B[t, :])  # column t of A, row t of B
        else:
            await step(dut, zeros, zeros)  # drain
    return unpack(dut.acc_all.value, n, 32), unpack(dut.q_all.value, n, 8)


# ---------------------------------------------------------------- tiling


async def run_layer(dut, A, W, shift, use_relu):
    """Run a whole layer on the chip, N output neurons per pass.

    A:        (N x K) inputs for N digits
    W:        (K x out) weights, any number of columns
    use_relu: True keeps the relu_quant results (layer 1),
              False keeps the raw sums (layer 2)
    Returns   (N x out) results.

    W is padded with zero columns up to a multiple of N. Zero weights give zero
    sums, so the padding never changes the real neurons.
    """
    n = get_n(dut)
    out = W.shape[1]
    pad = (-out) % n
    Wp = np.pad(W, ((0, 0), (0, pad)))

    parts = []
    for c in range(0, Wp.shape[1], n):
        B = Wp[:, c : c + n]
        acc, q = await run_pass(dut, A, B, shift)
        parts.append(q if use_relu else acc)

    return np.hstack(parts)[:, :out]


@cocotb.test()
async def run_net(dut):
    n = get_n(dut)
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.int64)
    d = np.load(WEIGHTS)
    W1q = d["W1q"].astype(np.int64)
    W2q = d["W2q"].astype(np.int64)
    shift1 = int(d["shift1"])
    test_idx = d["test_idx"][: int(os.environ.get("NUM_DIGITS", len(d["test_idx"])))]

    await reset(dut)

    chip_preds = []
    for start in range(0, len(test_idx), n):
        batch = test_idx[start : start + n]
        real = len(batch)

        # the last batch can be short: pad with all-zero digits up to N rows
        A = np.pad(X[batch], ((0, n - real), (0, 0)))

        h = await run_layer(dut, A, W1q, shift1, use_relu=True)
        scores = await run_layer(dut, h, W2q, 0, use_relu=False)
        h, scores = h[:real], scores[:real]

        g_h, g_scores, _ = golden_forward(X[batch], W1q, W2q, shift1)
        assert np.array_equal(h, g_h), (
            f"hidden layer mismatch for digits {batch}:\nchip\n{h}\ngolden\n{g_h}"
        )
        assert np.array_equal(scores, g_scores), (
            f"score mismatch for digits {batch}:\nchip\n{scores}\ngolden\n{g_scores}"
        )

        chip_preds.extend(np.argmax(scores, axis=1))

        if start % 40 == 0:
            dut._log.info(f"{start + real} / {len(test_idx)} digits done")

    chip_preds = np.array(chip_preds)
    correct = int((chip_preds == y[test_idx]).sum())
    acc = 100 * correct / len(test_idx)
    dut._log.info(
        f"chip matches golden on all {len(test_idx)} digits, "
        f"accuracy {correct}/{len(test_idx)} = {acc:.2f}%"
    )
