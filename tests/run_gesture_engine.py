"""Run the int8 gesture CNN on tile_engine (A and B buffers on the chip).

Run from the tests folder:
    make gesture_engine                        first 40 test gestures
    NUM_GESTURES=4 make gesture_engine         quick check

Same net and same golden checks as run_gesture.py. The difference is how the data
gets in: the outside loads the buffers and pulses start, and the chip runs the passes
by itself, back to back with no gap (the first flag starts each PE's next sum).

Weights live on the chip: every filter group of every layer is written into b_buf
once, at startup, each in its own region. A pass names its region with b_base, so
per gesture only the A tiles (windows) are sent. They stream through two A banks.

Every byte written into a buffer is counted, so at the end you can compare with
run_gesture.py, which sent both A and B again on every pass (the "before" column).
"""

import os
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge
from cocotb.utils import get_sim_time
from gesture_model.gesture_data import GESTURES, load
from gesture_model.gesture_measure import bytes_in, layer_shapes
from gesture_model.gesture_quantize import (
    conv_acc,
    golden_forward,
    im2col,
    maxpool,
    quantize_inputs,
    relu_quant,
)

WEIGHTS = (
    Path(__file__).resolve().parent.parent
    / "python"
    / "gesture_model"
    / "gesture_weights_int8.npz"
)

# bytes written into each buffer, per layer (load_a / load_b add to these)
bytes_sent = {}
layer = {"name": None}
weight_bytes = {"total": 0}  # written once at startup, not per gesture


def now_cycles():
    return get_sim_time("ns") / 10  # the clock period is 10 ns


# ---------------------------------------------------------------- chip plumbing


def get_n(dut):
    return int(dut.N.value)


def get_aw(dut):
    return int(dut.AW.value)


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


class Monitor:
    """Watches the engine every cycle: when each pass begins feeding, and every done pulse."""

    def __init__(self):
        self.begins = 0   # passes that have begun feeding
        self.results = [] # (acc, q) for every done pulse, in pass order

    async def run(self, dut):
        n, aw = get_n(dut), get_aw(dut)
        ready_before = 1
        while True:
            await RisingEdge(dut.clk)
            await ReadOnly()
            ready = int(dut.ready.value)
            if ready and not ready_before:
                self.begins += 1  # the pending pass just began
            ready_before = ready
            if int(dut.done.value) == 1:
                self.results.append(
                    (unpack(dut.acc_all.value, n, aw), unpack(dut.q_all.value, n, 8))
                )


mon = Monitor()


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await FallingEdge(dut.clk)
    dut.rst.value = 1
    for sig in (
        "start",
        "k_len",
        "shift",
        "a_bank",
        "b_base",
        "a_we",
        "b_we",
        "a_addr",
        "b_addr",
        "a_data",
        "b_data",
    ):
        getattr(dut, sig).value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    cocotb.start_soon(mon.run(dut))


def count_bytes(which, nbytes):
    per_layer = bytes_sent.setdefault(layer["name"], {"A": 0, "B": 0})
    per_layer[which] += nbytes


async def wait_until(dut, cond):
    while not cond():
        await FallingEdge(dut.clk)


async def load_b(dut, B, base):
    """B tile is (K x N): K numbers for each of N filters. b_buf[base + k] = row k.
    Only while the engine is idle."""
    n = get_n(dut)
    assert B.shape[1] == n, f"load_b wants exactly {n} columns (pad first), got {B.shape}"
    await FallingEdge(dut.clk)
    await wait_until(dut, lambda: int(dut.busy.value) == 0)
    for k in range(B.shape[0]):
        dut.b_we.value = 1
        dut.b_addr.value = base + k
        dut.b_data.value = pack(B[k, :])
        await FallingEdge(dut.clk)
    dut.b_we.value = 0
    weight_bytes["total"] += B.size


def pad_filters(W, n):
    """(K x out) -> (K x out padded to a multiple of n), zero filters on the right."""
    return np.pad(W, ((0, 0), (0, (-W.shape[1]) % n)))


async def load_weights(dut, mats):
    """Write every filter group of every layer into b_buf once.
    mats: {layer name: (K x out) matrix}. Returns {layer name: [base of each group]}."""
    n = get_n(dut)
    depth = 1 << int(dut.BKW.value)
    bases, next_free = {}, 0
    for name, W in mats.items():
        Wp = pad_filters(W, n)
        bases[name] = []
        for c in range(0, Wp.shape[1], n):
            assert next_free + Wp.shape[0] <= depth, "weights do not fit in b_buf"
            await load_b(dut, Wp[:, c : c + n], next_free)
            bases[name].append(next_free)
            next_free += Wp.shape[0]
    return bases


async def start_and_load(dut, A, bank, shift, base):
    """Pulse start on the same cycle as writing column 0 of the A tile into `bank`,
    then one column per cycle. The engine never reads a column before it is written,
    so the pass can begin (or wait in the pending slot) while its A streams in."""
    n = get_n(dut)
    kw = int(dut.KW.value)
    assert A.shape[0] == n, f"A tile wants exactly {n} rows (pad first), got {A.shape}"
    for k in range(A.shape[1]):
        await FallingEdge(dut.clk)
        dut.start.value = int(k == 0)
        if k == 0:
            dut.k_len.value = A.shape[1]
            dut.shift.value = shift
            dut.a_bank.value = bank
            dut.b_base.value = base
        dut.a_we.value = 1
        dut.a_addr.value = (bank << kw) | k
        dut.a_data.value = pack(A[:, k])
        if k == 0:
            await RisingEdge(dut.clk)
            await ReadOnly()
            if int(dut.ready.value) == 1:
                mon.begins += 1  # the slot stayed empty: the pass began at once
    await FallingEdge(dut.clk)
    dut.start.value = 0
    count_bytes("A", A.size)


# ---------------------------------------------------------------- layers on the engine


async def engine_layer(dut, A, bases, out, shift, use_relu):
    """One whole layer on tile_engine, every pass back to back in one stream.

    A:     (M x K) every window (or, for fc, the one flattened input)
    bases: where each group of n filters already sits in b_buf (from load_weights)
    out:   number of real filters
    Returns (M x out): relu_quant results if use_relu, raw sums if not.

    Every (filter group, window group) pair is one pass. Pass p starts as soon as
    pass p-1 has begun feeding (then the other A bank is free), so the array never waits.
    """
    n = get_n(dut)
    M = A.shape[0]
    Ap = np.pad(A, ((0, (-M) % n), (0, 0)))  # zero windows at the bottom
    Mp = Ap.shape[0]
    res = np.zeros((Mp, n * len(bases)), dtype=np.int64)

    passes = [(g, r) for g in range(len(bases)) for r in range(0, Mp, n)]
    first_result = len(mon.results)
    begun = mon.begins
    for p, (g, r) in enumerate(passes):
        await wait_until(dut, lambda: mon.begins >= begun + p)
        await start_and_load(dut, Ap[r : r + n], p % 2, shift, bases[g])
    dut.a_we.value = 0
    await wait_until(dut, lambda: len(mon.results) >= first_result + len(passes))
    for p, (g, r) in enumerate(passes):
        acc, q = mon.results[first_result + p]
        res[r : r + n, g * n : g * n + n] = q if use_relu else acc

    return res[:M, :out]


def conv_b(Wq):
    """Conv filters (F, C, k) as the B matrix (C*k x F): one filter per column."""
    F, C, k = Wq.shape
    return Wq.reshape(F, C * k).T


async def conv_on_engine(dut, x, bases, F, shift):
    """like conv_on_chip in run_gesture.py, but one engine_layer call
    does every window: im2col(x), the filters already in b_buf, then maxpool."""
    win = await engine_layer(dut, im2col(x), bases, F, shift, True)
    return maxpool(win.T)


async def fc_on_engine(dut, h, bases, out):
    """h flattened is the A matrix (1 row), raw sums. Return the 8 scores."""
    scores = await engine_layer(dut, h.reshape(1, -1), bases, out, 0, False)
    return scores[0]


# ---------------------------------------------------------------- the run


@cocotb.test()
async def run_gesture_engine(dut):
    d = load()
    w = np.load(WEIGHTS)
    W1q, W2q, Wfq = (w[k].astype(np.int64) for k in ("W1q", "W2q", "Wfq"))
    shift1, shift2 = int(w["shift1"]), int(w["shift2"])
    count = int(os.environ.get("NUM_GESTURES", 40))
    X = quantize_inputs(d["X_test"][:count])
    y = d["y_test"][:count]

    await reset(dut)
    bases = await load_weights(
        dut, {"conv1": conv_b(W1q), "conv2": conv_b(W2q), "fc": Wfq.T}
    )
    chip_preds = []
    layer_cycles = {"conv1": 0, "conv2": 0, "fc": 0}

    for i, x in enumerate(X):
        g_h1 = maxpool(relu_quant(conv_acc(x, W1q), shift1))
        g_h2 = maxpool(relu_quant(conv_acc(g_h1, W2q), shift2))
        g_scores = golden_forward(x, W1q, W2q, Wfq, shift1, shift2)

        t0 = now_cycles()
        layer["name"] = "conv1"
        h1 = await conv_on_engine(dut, x, bases["conv1"], W1q.shape[0], shift1)
        t1 = now_cycles()
        assert h1 is not None, "conv_on_engine returned nothing"
        assert np.array_equal(
            h1, g_h1
        ), f"conv1 mismatch on gesture {i} ({GESTURES[y[i]]})"

        layer["name"] = "conv2"
        h2 = await conv_on_engine(dut, h1, bases["conv2"], W2q.shape[0], shift2)
        t2 = now_cycles()
        assert np.array_equal(
            h2, g_h2
        ), f"conv2 mismatch on gesture {i} ({GESTURES[y[i]]})"

        layer["name"] = "fc"
        scores = await fc_on_engine(dut, h2, bases["fc"], Wfq.shape[0])
        t3 = now_cycles()
        assert scores is not None, "fc_on_engine returned nothing"
        assert np.array_equal(
            scores, g_scores
        ), f"fc mismatch on gesture {i} ({GESTURES[y[i]]})"

        chip_preds.append(np.argmax(scores))
        layer_cycles["conv1"] += t1 - t0
        layer_cycles["conv2"] += t2 - t1
        layer_cycles["fc"] += t3 - t2
        if (i + 1) % 10 == 0:
            dut._log.info(f"{i + 1} / {count} gestures done")

    acc = 100 * np.mean(np.array(chip_preds) == y)
    dut._log.info(f"chip matches golden on all {count} gestures, accuracy {acc:.2f}%")

    before = {name: bytes_in(M, K, out) for name, M, K, out in layer_shapes()}
    lines = [
        "",
        f"{'layer':6} {'A bytes':>8} {'B bytes':>8} {'total':>7} {'before':>7} {'cycles':>7}",
    ]
    for name in ("conv1", "conv2", "fc"):
        a = bytes_sent[name]["A"] / count
        b = bytes_sent[name]["B"] / count
        c = layer_cycles[name] / count
        lines.append(
            f"{name:6} {a:8.0f} {b:8.0f} {a + b:7.0f} {before[name]:7} {c:7.0f}"
        )
    total = sum(v["A"] + v["B"] for v in bytes_sent.values()) / count
    lines.append(
        f"total bytes per gesture: {total:.0f} (before: {sum(before.values())})"
    )
    lines.append(f"weights: {weight_bytes['total']} bytes, written once at startup")
    lines.append(f"N = {get_n(dut)}, accumulators {get_aw(dut)} bits")
    lines.append("cycles include loading the buffers (one entry per clock)")
    dut._log.info("\n".join(lines))
