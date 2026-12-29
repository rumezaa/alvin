"""Tests for tile_engine: two on-chip buffers (A and B) + pass_ctrl + layer_unit.

How every test talks to the chip:
    1. load_a / load_b write the tile into the buffers, one entry per clock:
           a_buf[k] = column k of A  (lane i = A[i][k])
           b_buf[k] = row k of B     (lane j = B[k][j])
    2. go() pulses start for one cycle with k_len = K, then waits for done.
    3. While done = 1, acc_all must equal A @ B, and q_all must equal
       relu_quant(A @ B, shift) = min(max(sum, 0) >> shift, 127).

Inputs are set just after a falling edge and outputs are read just after the
next rising edge (ReadOnly), like in test_pass_ctrl.py.
"""

import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

# ---------------------------------------------------------------- helpers


def get_n(dut):
    return int(dut.N.value)


def pack(values, width=8):
    mask = (1 << width) - 1
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & mask) << (k * width)
    return out


def unpack(dut, name, n, width):
    bits = getattr(dut, name).value
    assert bits.is_resolvable, (
        f"{name} has x or z bits: is it connected all the way from layer_unit? "
        "Also check that a_col / b_row are 0 outside FEED (a buffer entry that "
        "was never written reads as x)."
    )
    raw = bits.to_unsigned()
    mask, top = (1 << width) - 1, 1 << (width - 1)
    m = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            w = (raw >> ((i * n + j) * width)) & mask
            m[i, j] = w - (1 << width) if w & top else w
    return m


def relu_quant(x, shift):
    return np.minimum(np.maximum(x, 0) >> shift, 127)


def rand_tile(rng, rows, cols, lo=-128, hi=127):
    return rng.integers(lo, hi + 1, size=(rows, cols), dtype=np.int64)


def bit(sig):
    v = sig.value
    assert v.is_resolvable, f"{sig._name} has x or z bits: is it connected?"
    return int(v)


async def start_clock(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset(dut)


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst.value = 1
    dut.start.value = 0
    dut.k_len.value = 0
    dut.shift.value = 0
    dut.a_we.value = 0
    dut.b_we.value = 0
    dut.a_addr.value = 0
    dut.b_addr.value = 0
    dut.a_data.value = 0
    dut.b_data.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0


async def load_a(dut, A):
    """A is (N x K). Writes column k of A into a_buf[k], one per clock."""
    for k in range(A.shape[1]):
        await FallingEdge(dut.clk)
        dut.a_we.value = 1
        dut.a_addr.value = k
        dut.a_data.value = pack(A[:, k])
    await FallingEdge(dut.clk)
    dut.a_we.value = 0


async def load_b(dut, B):
    """B is (K x N). Writes row k of B into b_buf[k], one per clock."""
    for k in range(B.shape[0]):
        await FallingEdge(dut.clk)
        dut.b_we.value = 1
        dut.b_addr.value = k
        dut.b_data.value = pack(B[k, :])
    await FallingEdge(dut.clk)
    dut.b_we.value = 0


async def go(dut, K, shift, again=False):
    """Pulse start, wait for done. Returns (acc, q) read while done = 1.

    done must come exactly K + 2N - 1 cycles after the edge that saw start
    (CLEAR 1 + FEED K + DRAIN 2(N-1), then DONE).
    again=True means we are already sitting in DONE (back to back).
    """
    n = get_n(dut)
    if not again:
        await FallingEdge(dut.clk)
    dut.start.value = 1
    dut.k_len.value = K
    dut.shift.value = shift
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert bit(dut.busy) == 1, "busy should be 1 right after start (CLEAR)"
    await FallingEdge(dut.clk)
    dut.start.value = 0
    want = K + 2 * n - 1
    for cycle in range(1, want + 1):
        await RisingEdge(dut.clk)
        await ReadOnly()
        d = bit(dut.done)
        if cycle < want:
            assert d == 0, f"K = {K}: done came early, at cycle {cycle} (expected {want})"
        else:
            assert d == 1, f"K = {K}: done should be 1 at cycle {want}"
    return unpack(dut, "acc_all", n, 32), unpack(dut, "q_all", n, 8)


def check(acc, q, A, B, shift, what):
    want = A @ B
    assert np.array_equal(acc, want), (
        f"{what}: acc_all is wrong\nchip\n{acc}\nexpected A @ B\n{want}"
    )
    wq = relu_quant(want, shift)
    assert np.array_equal(q, wq), (
        f"{what}: q_all is wrong (shift {shift})\nchip\n{q}\nexpected\n{wq}"
    )


async def one_tile(dut, A, B, shift, what):
    await load_a(dut, A)
    await load_b(dut, B)
    acc, q = await go(dut, A.shape[1], shift)
    check(acc, q, A, B, shift, what)


# ---------------------------------------------------------------- tests


@cocotb.test()
async def test_identity(dut):
    """B = identity (K = N), so the answer is just A. The simplest possible pass."""
    await start_clock(dut)
    n = get_n(dut)
    A = np.arange(1, n * n + 1, dtype=np.int64).reshape(n, n)
    await one_tile(dut, A, np.eye(n, dtype=np.int64), 0, "A @ identity")


@cocotb.test()
async def test_one_tile(dut):
    """One random tile, K = 7, full int8 range."""
    await start_clock(dut)
    rng = np.random.default_rng(1)
    n = get_n(dut)
    await one_tile(dut, rand_tile(rng, n, 7), rand_tile(rng, 7, n), 8, "K = 7")


@cocotb.test()
async def test_k1(dut):
    """K = 1: only buffer entry 0 is used, FEED lasts one cycle."""
    await start_clock(dut)
    rng = np.random.default_rng(2)
    n = get_n(dut)
    await one_tile(dut, rand_tile(rng, n, 1), rand_tile(rng, 1, n), 4, "K = 1")


@cocotb.test()
async def test_gesture_lengths(dut):
    """The K of each gesture layer: 15 (conv1), 40 (conv2), 144 (fc)."""
    await start_clock(dut)
    rng = np.random.default_rng(3)
    n = get_n(dut)
    for K in (15, 40, 144):
        await one_tile(dut, rand_tile(rng, n, K), rand_tile(rng, K, n), 8, f"K = {K}")


@cocotb.test()
async def test_b_stays(dut):
    """The point of M5b: load B once, then run 5 different A tiles against it.
    If B didn't stay in its buffer, passes 2..5 would be wrong."""
    await start_clock(dut)
    rng = np.random.default_rng(4)
    n, K = get_n(dut), 15
    B = rand_tile(rng, K, n)
    await load_b(dut, B)
    for p in range(5):
        A = rand_tile(rng, n, K)
        await load_a(dut, A)
        acc, q = await go(dut, K, 8)
        check(acc, q, A, B, 8, f"pass {p + 1} with the same B")


@cocotb.test()
async def test_a_and_b_separate(dut):
    """Writing A must not change B and the other way around: a_we only writes
    a_buf, b_we only writes b_buf. (Loads B, then A, then checks.)"""
    await start_clock(dut)
    rng = np.random.default_rng(5)
    n, K = get_n(dut), 6
    A, B = rand_tile(rng, n, K), rand_tile(rng, K, n)
    await load_b(dut, B)
    await load_a(dut, A)
    acc, q = await go(dut, K, 6)
    check(acc, q, A, B, 6, "B loaded before A")


@cocotb.test()
async def test_rerun_clears(dut):
    """Run the same tile twice without reloading. The second answer must be A @ B
    again, not 2 * (A @ B): CLEAR has to zero the accumulators."""
    await start_clock(dut)
    rng = np.random.default_rng(6)
    n, K = get_n(dut), 9
    A, B = rand_tile(rng, n, K), rand_tile(rng, K, n)
    await one_tile(dut, A, B, 7, "first run")
    acc, q = await go(dut, K, 7)
    check(acc, q, A, B, 7, "second run (same buffers)")


@cocotb.test()
async def test_back_to_back(dut):
    """start again during the DONE cycle: the next pass begins with no gap."""
    await start_clock(dut)
    rng = np.random.default_rng(7)
    n, K = get_n(dut), 5
    A, B = rand_tile(rng, n, K), rand_tile(rng, K, n)
    await one_tile(dut, A, B, 5, "first pass")
    await FallingEdge(dut.clk)  # we are in DONE right now
    acc, q = await go(dut, K, 5, again=True)
    check(acc, q, A, B, 5, "back to back pass")


@cocotb.test()
async def test_relu_quant_shifts(dut):
    """Same tile with different shifts. q_all follows the shift, acc_all stays."""
    await start_clock(dut)
    rng = np.random.default_rng(8)
    n, K = get_n(dut), 12
    A = rand_tile(rng, n, K, 0, 127)
    B = rand_tile(rng, K, n)
    await load_a(dut, A)
    await load_b(dut, B)
    for shift in (0, 5, 8, 12, 31):
        acc, q = await go(dut, K, shift)
        check(acc, q, A, B, shift, f"shift {shift}")


@cocotb.test()
async def test_random(dut):
    """20 random tiles, random K (1 .. 144), random shift."""
    await start_clock(dut)
    rng = np.random.default_rng(9)
    random.seed(9)
    n = get_n(dut)
    for t in range(20):
        K, shift = random.randint(1, 144), random.randint(0, 12)
        A, B = rand_tile(rng, n, K), rand_tile(rng, K, n)
        await one_tile(dut, A, B, shift, f"random tile {t} (K = {K})")
