"""Tests for net_engine: the whole gesture CNN on the chip.

Every test talks to the chip the way the UART will later:
    1. load_weights: every layer's B into b_buf once (conv1 at 0, conv2 at 15, fc at 55)
    2. write_input: the 156 input bytes, x[c][t] at address c*52 + t
    3. run: pulse start, wait for done, read gesture and scores

And every test checks the chip against the golden model in gesture_quantize.py, layer by
layer: h1 and h2 are read straight out of the chip's activation memories (h1_mem, h2_mem),
so a bug shows up in the layer where it happens, not just in the final answer.

Tests:
    test_real_gestures     your trained int8 weights, real test gestures (NUM_GESTURES, default 20)
    test_random            random weights, inputs and shifts (both signs, the full int8 range)
    test_clipping          big weights and shift 0, so relu_quant clips at 127 everywhere
    test_all_negative      every conv sum negative: relu makes h1 all zeros, scores all 0
    test_ties              equal scores: the answer is the first one, like np.argmax
    test_back_to_back      runs one after another without reset; writes while busy are ignored
    test_timing            every run takes exactly the same number of cycles
"""

import os
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge
from gesture_model.gesture_quantize import (
    conv_acc,
    maxpool,
    quantize_inputs,
    relu_quant,
)

WEIGHTS = Path(__file__).resolve().parent.parent / "python" / "gesture_model" / "gesture_weights_int8.npz"

L_IN, KS, F, NCLS = 52, 5, 8, 8
P1, P2 = (L_IN - KS + 1) // 2, ((L_IN - KS + 1) // 2 - KS + 1) // 2
C_IN = 3  # set from the chip's C_IN parameter by reset()


# ---------------------------------------------------------------- golden model


def golden(x, W1, W2, Wf, s1, s2):
    h1 = maxpool(relu_quant(conv_acc(x, W1), s1))
    h2 = maxpool(relu_quant(conv_acc(h1, W2), s2))
    scores = Wf @ h2.reshape(-1)
    return h1, h2, scores, int(np.argmax(scores))


# ---------------------------------------------------------------- chip plumbing


def get_n(dut):
    return int(dut.N.value)


def get_aw(dut):
    return int(dut.AW.value)


def pack(values, width=8):
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & ((1 << width) - 1)) << (k * width)
    return out


def unpack(raw, count, width, signed):
    vals = []
    for k in range(count):
        w = (raw >> (k * width)) & ((1 << width) - 1)
        if signed and w & (1 << (width - 1)):
            w -= 1 << width
        vals.append(w)
    return np.array(vals, dtype=np.int64)


async def reset(dut):
    global C_IN
    C_IN = int(dut.C_IN.value)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await FallingEdge(dut.clk)
    dut.rst.value = 1
    for name in ("in_we", "in_addr", "in_data", "b_we", "b_addr", "b_data", "shift1", "shift2", "start"):
        getattr(dut, name).value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0


def conv_b(W):
    """(F, C, k) filters -> (C*k x F): one filter per column, matching im2col's column order."""
    Fo, C, k = W.shape
    return W.reshape(Fo, C * k).T


async def load_weights(dut, W1, W2, Wf):
    n = get_n(dut)
    rows = []
    for B in (conv_b(W1), conv_b(W2), Wf.T):
        B = np.pad(B, ((0, 0), (0, n - B.shape[1])))
        rows.extend(B)
    await FallingEdge(dut.clk)
    for addr, row in enumerate(rows):
        dut.b_we.value = 1
        dut.b_addr.value = addr
        dut.b_data.value = pack(row)
        await FallingEdge(dut.clk)
    dut.b_we.value = 0


async def write_input(dut, x):
    await FallingEdge(dut.clk)
    for addr, v in enumerate(x.reshape(-1)):
        dut.in_we.value = 1
        dut.in_addr.value = addr
        dut.in_data.value = int(v) & 0xFF
        await FallingEdge(dut.clk)
    dut.in_we.value = 0


async def run(dut, s1, s2, timeout=5000):
    """Pulse start, wait for done. Returns (cycles from start to done, gesture, scores)."""
    await FallingEdge(dut.clk)
    dut.shift1.value = s1
    dut.shift2.value = s2
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.start.value = 0
    for cycles in range(1, timeout):
        await RisingEdge(dut.clk)
        await ReadOnly()
        if int(dut.done.value) == 1:
            scores = unpack(dut.scores.value.to_unsigned(), NCLS, get_aw(dut), True)
            return cycles, int(dut.gesture.value), scores
    raise AssertionError(f"done never came within {timeout} cycles")


def read_h(dut):
    h1 = unpack(dut.h1_mem.value.to_unsigned(), F * P1, 8, False).reshape(F, P1)
    h2 = unpack(dut.h2_mem.value.to_unsigned(), F * P2, 8, False).reshape(F, P2)
    return h1, h2


async def check(dut, x, W1, W2, Wf, s1, s2, what):
    """Write x, run, compare every layer with the golden model. Returns the cycle count."""
    await write_input(dut, x)
    cycles, gesture, scores = await run(dut, s1, s2)
    h1, h2 = read_h(dut)
    g_h1, g_h2, g_scores, g_gesture = golden(x, W1, W2, Wf, s1, s2)
    for name, got, want in (("h1", h1, g_h1), ("h2", h2, g_h2)):
        if not np.array_equal(got, want):
            bad = np.argwhere(got != want)[0]
            raise AssertionError(
                f"{what}: {name} wrong first at [filter {bad[0]}, position {bad[1]}]: "
                f"chip {got[tuple(bad)]}, golden {want[tuple(bad)]}"
            )
    assert np.array_equal(scores, g_scores), f"{what}: scores chip {scores} golden {g_scores}"
    assert gesture == g_gesture, f"{what}: gesture chip {gesture} golden {g_gesture} (scores {scores})"
    return cycles


def rand_weights(rng, lo=-127, hi=128):
    return (
        rng.integers(lo, hi, size=(F, C_IN, KS)),
        rng.integers(lo, hi, size=(F, F, KS)),
        rng.integers(lo, hi, size=(NCLS, F * P2)),
    )


# ---------------------------------------------------------------- tests


@cocotb.test()
async def test_real_gestures(dut):
    """Your trained weights on real test gestures: every layer must equal the golden model."""
    from gesture_model.gesture_data import load

    await reset(dut)
    w = np.load(WEIGHTS)
    W1, W2, Wf = (w[k].astype(np.int64) for k in ("W1q", "W2q", "Wfq"))
    if W1.shape[1] != C_IN:
        dut._log.info(f"skipped: the saved weights take {W1.shape[1]} channels, this chip {C_IN}")
        return
    s1, s2 = int(w["shift1"]), int(w["shift2"])
    await load_weights(dut, W1, W2, Wf)

    count = int(os.environ.get("NUM_GESTURES", 20))
    d = load()
    X = quantize_inputs(d["X_test"][:count])
    y = d["y_test"][:count]
    right = 0
    for i, x in enumerate(X):
        cycles = await check(dut, x, W1, W2, Wf, s1, s2, f"gesture {i}")
        right += int(dut.gesture.value) == y[i]
    dut._log.info(
        f"{count} gestures: chip = golden at every layer, {right}/{count} right, "
        f"{cycles} cycles from start to done"
    )


@cocotb.test()
async def test_random(dut):
    """Random weights, random int8 inputs (-128..127) and random shifts."""
    await reset(dut)
    rng = np.random.default_rng(1)
    for r in range(6):
        W1, W2, Wf = rand_weights(rng)
        await load_weights(dut, W1, W2, Wf)
        for _ in range(2):
            x = rng.integers(-128, 128, size=(C_IN, L_IN))
            s1, s2 = int(rng.integers(4, 14)), int(rng.integers(4, 14))
            await check(dut, x, W1, W2, Wf, s1, s2, f"random set {r}, shifts {s1}/{s2}")


@cocotb.test()
async def test_clipping(dut):
    """Big positive weights and inputs with shift 0: relu_quant clips to 127 almost everywhere."""
    await reset(dut)
    rng = np.random.default_rng(2)
    W1, W2, Wf = rand_weights(rng, 60, 128)
    await load_weights(dut, W1, W2, Wf)
    x = rng.integers(60, 128, size=(C_IN, L_IN))
    await check(dut, x, W1, W2, Wf, 0, 0, "clipping")
    h1, _ = read_h(dut)
    assert (h1 == 127).all(), "expected every h1 value clipped to 127"


@cocotb.test()
async def test_all_negative(dut):
    """Positive inputs, negative conv1 weights: every conv1 sum < 0, so relu gives zeros."""
    await reset(dut)
    rng = np.random.default_rng(3)
    _, W2, Wf = rand_weights(rng)
    W1 = -rng.integers(1, 128, size=(F, C_IN, KS))
    await load_weights(dut, W1, W2, Wf)
    x = rng.integers(1, 128, size=(C_IN, L_IN))
    await check(dut, x, W1, W2, Wf, 3, 3, "all negative")
    h1, h2 = read_h(dut)
    assert not h1.any() and not h2.any(), "h1 and h2 should be all zeros"
    assert int(dut.gesture.value) == 0, "all scores are 0, so the answer is class 0"


@cocotb.test()
async def test_ties(dut):
    """fc rows 0..2 are all zero, rows 5 and 6 are equal and the biggest: answer 5."""
    await reset(dut)
    rng = np.random.default_rng(4)
    W1, W2, _ = rand_weights(rng, 0, 128)
    Wf = -rng.integers(1, 20, size=(NCLS, F * P2))
    Wf[0:3] = 0
    Wf[5] = rng.integers(1, 20, size=F * P2)
    Wf[6] = Wf[5]
    await load_weights(dut, W1, W2, Wf)
    x = rng.integers(0, 128, size=(C_IN, L_IN))
    await check(dut, x, W1, W2, Wf, 8, 8, "ties")
    assert int(dut.gesture.value) == 5, f"expected 5 (first of the tied best), got {int(dut.gesture.value)}"


@cocotb.test()
async def test_back_to_back(dut):
    """Five runs in a row, no reset in between. During one run, junk is written to x_mem and
    b_buf: the chip must ignore it (writes only count while busy = 0)."""
    await reset(dut)
    rng = np.random.default_rng(5)
    W1, W2, Wf = rand_weights(rng)
    await load_weights(dut, W1, W2, Wf)
    for r in range(5):
        x = rng.integers(-128, 128, size=(C_IN, L_IN))
        if r != 2:
            await check(dut, x, W1, W2, Wf, 9, 9, f"run {r}")
            continue
        await write_input(dut, x)
        await FallingEdge(dut.clk)
        dut.shift1.value = 9
        dut.shift2.value = 9
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        assert int(dut.busy.value) == 1, "busy should be 1 right after start"
        for a in range(100):  # junk while busy
            dut.in_we.value = 1
            dut.in_addr.value = a
            dut.in_data.value = 0x55
            dut.b_we.value = 1
            dut.b_addr.value = a
            dut.b_data.value = pack([0x7F] * get_n(dut))
            await FallingEdge(dut.clk)
        dut.in_we.value = 0
        dut.b_we.value = 0
        while int(dut.busy.value) == 1:
            await FallingEdge(dut.clk)
        h1, h2 = read_h(dut)
        g_h1, g_h2, g_scores, g_gesture = golden(x, W1, W2, Wf, 9, 9)
        assert np.array_equal(h1, g_h1) and np.array_equal(h2, g_h2), "writes while busy changed the result"
        assert int(dut.gesture.value) == g_gesture, "writes while busy changed the answer"
    # and the weights were not touched either
    await check(dut, rng.integers(-128, 128, size=(C_IN, L_IN)), W1, W2, Wf, 9, 9, "after junk")


@cocotb.test()
async def test_timing(dut):
    """The chip has no data-dependent waits, so every run takes the same number of cycles."""
    await reset(dut)
    rng = np.random.default_rng(6)
    W1, W2, Wf = rand_weights(rng)
    await load_weights(dut, W1, W2, Wf)
    counts = set()
    for _ in range(3):
        counts.add(await check(dut, rng.integers(-128, 128, size=(C_IN, L_IN)), W1, W2, Wf, 9, 9, "timing"))
    assert len(counts) == 1, f"runs took different cycle counts: {sorted(counts)}"
    n = next(iter(counts))
    dut._log.info(f"one gesture: {n} cycles from start to done = {n / 100:.2f} us at 100 MHz")
