"""Tests for systolic_array. Spec: CLAUDE.md -> "Module 2: systolic_array".

The array does not skew its own inputs yet, so Python does it here:
at tick t, row i gets A[i][t - i] and column j gets B[t - j][j] (0 when out of range).
Then the a for k and the b for k meet at PE[i][j] on the same tick.
After K + 2*(N-1) ticks, PE[i][j] holds C[i][j] = sum over k of A[i][k] * B[k][j].

When a test fails it prints the expected and actual C matrices side by side.
Tip: a wrong ROW usually means an 'a' wire problem, a wrong COLUMN a 'b' wire problem.
"""
import random

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge


def get_n(dut):
    return int(dut.N.value)


def pack(values, width=8):
    """[v0, v1, ...] -> one integer with v0 in the lowest bits (two's complement)."""
    mask = (1 << width) - 1
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & mask) << (k * width)
    return out


def read_acc(dut):
    """acc_all -> N x N numpy array of signed ints."""
    n = get_n(dut)
    bits = dut.acc_all.value
    assert bits.is_resolvable, (
        "acc_all has x or z bits, so some accumulators are not driven.\n"
        "z = a wire connected to nothing (a PE's acc not hooked up to acc_all?)\n"
        "x = unknown (a wire driven twice, or a register never reset?)\n"
        f"acc_all = {bits}"
    )
    raw = bits.to_unsigned()
    c = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            word = (raw >> ((i * n + j) * 32)) & 0xFFFFFFFF
            c[i, j] = word - (1 << 32) if word & 0x80000000 else word
    return c


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.clear.value = 0
    dut.en.value = 0
    dut.a_left.value = 0
    dut.b_top.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a_vec=None, b_vec=None, en=1, clear=0):
    """Drive one tick: change inputs on the falling edge, PEs work on the rising edge."""
    n = get_n(dut)
    await FallingEdge(dut.clk)
    dut.clear.value = clear
    dut.en.value = en
    dut.a_left.value = pack(a_vec if a_vec is not None else [0] * n)
    dut.b_top.value = pack(b_vec if b_vec is not None else [0] * n)
    await RisingEdge(dut.clk)
    await ReadOnly()


async def run_matmul(dut, A, B):
    """Clear, feed A (N x K) and B (K x N) with skewing, return the array's C."""
    n = get_n(dut)
    k_len = A.shape[1]
    await step(dut, clear=1)
    for t in range(k_len + 2 * (n - 1)):
        a_vec = [A[i, t - i] if 0 <= t - i < k_len else 0 for i in range(n)]
        b_vec = [B[t - j, j] if 0 <= t - j < k_len else 0 for j in range(n)]
        await step(dut, a_vec, b_vec)
    return read_acc(dut)


def check(got, want, what):
    assert np.array_equal(got, want), f"{what}\nexpected C:\n{want}\ngot C:\n{got}\nwrong spots (True = wrong):\n{got != want}"


# ---------------- tests ----------------

@cocotb.test()
async def test_reset(dut):
    """After reset every accumulator is 0."""
    await setup(dut)
    await ReadOnly()
    check(read_acc(dut), np.zeros((get_n(dut),) * 2, dtype=np.int64), "after reset")


@cocotb.test()
async def test_identity(dut):
    """A x I == A. Small numbers, easy to read in a waveform."""
    await setup(dut)
    n = get_n(dut)
    A = np.arange(1, n * n + 1, dtype=np.int64).reshape(n, n)
    I = np.eye(n, dtype=np.int64)
    check(await run_matmul(dut, A, I), A, "A x identity should equal A")


@cocotb.test()
async def test_square_random(dut):
    """Random N x N times N x N, compared with numpy.matmul."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(1)
    for trial in range(5):
        A = rng.integers(-128, 128, (n, n), dtype=np.int64)
        B = rng.integers(-128, 128, (n, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"trial {trial}")


@cocotb.test()
async def test_long_k(dut):
    """K much longer than N (like a real layer: 64 inputs per dot product)."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(2)
    for k_len in [1, 7, 64]:
        A = rng.integers(-128, 128, (n, k_len), dtype=np.int64)
        B = rng.integers(-128, 128, (k_len, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"K = {k_len}")


@cocotb.test()
async def test_back_to_back(dut):
    """Two matmuls in a row: clear must wipe the first answer completely."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(3)
    A1, B1 = (rng.integers(-128, 128, (n, n), dtype=np.int64) for _ in range(2))
    A2, B2 = (rng.integers(-128, 128, (n, n), dtype=np.int64) for _ in range(2))
    check(await run_matmul(dut, A1, B1), A1 @ B1, "first matmul")
    check(await run_matmul(dut, A2, B2), A2 @ B2, "second matmul (leftovers from the first?)")


@cocotb.test()
async def test_extremes(dut):
    """All -128, K = 64: the biggest possible sum, 64 * 16384 in every PE."""
    await setup(dut)
    n = get_n(dut)
    A = np.full((n, 64), -128, dtype=np.int64)
    B = np.full((64, n), -128, dtype=np.int64)
    check(await run_matmul(dut, A, B), A @ B, "all -128")


@cocotb.test()
async def test_enable_pause(dut):
    """Pausing (en=0) in the middle of feeding must not change the answer."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(4)
    A = rng.integers(-128, 128, (n, n), dtype=np.int64)
    B = rng.integers(-128, 128, (n, n), dtype=np.int64)
    await step(dut, clear=1)
    for t in range(n + 2 * (n - 1)):
        a_vec = [A[i, t - i] if 0 <= t - i < n else 0 for i in range(n)]
        b_vec = [B[t - j, j] if 0 <= t - j < n else 0 for j in range(n)]
        await step(dut, a_vec, b_vec)
        if t == 2:
            for _ in range(3):   # pause 3 ticks, with junk on the inputs
                await step(dut, [99] * n, [-99] * n, en=0)
    check(read_acc(dut), A @ B, "paused for 3 ticks at t=2")
