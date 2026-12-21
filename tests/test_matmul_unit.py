"""Tests for matmul_unit (skews + systolic array), compared against numpy.

Unlike the systolic_array tests, Python does no skewing here:
on tick t it sends column t of A and row t of B, plain, and the hardware
makes the staircase itself.
"""
import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge


def get_n(dut):
    return int(dut.N.value)


def pack(values, width=8):
    mask = (1 << width) - 1
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & mask) << (k * width)
    return out


def read_acc(dut):
    n = get_n(dut)
    bits = dut.acc_all.value
    assert bits.is_resolvable, (
        "acc_all has x or z bits, so something isn't driven.\n"
        "z = a wire connected to nothing (an instance output not hooked up?)\n"
        "x = unknown (a wire driven twice?)\n"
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
    dut.a_col.value = 0
    dut.b_row.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a_vec=None, b_vec=None, en=1, clear=0):
    n = get_n(dut)
    await FallingEdge(dut.clk)
    dut.clear.value = clear
    dut.en.value = en
    dut.a_col.value = pack(a_vec if a_vec is not None else [0] * n)
    dut.b_row.value = pack(b_vec if b_vec is not None else [0] * n)
    await RisingEdge(dut.clk)
    await ReadOnly()


async def run_matmul(dut, A, B, pause_at=None):
    """Clear, send plain column t of A and row t of B each tick, then zeros to drain."""
    n = get_n(dut)
    k_len = A.shape[1]
    await step(dut, clear=1)
    for t in range(k_len + 2 * (n - 1)):
        a_vec = A[:, t] if t < k_len else None      # column t of A: NO skewing in Python
        b_vec = B[t, :] if t < k_len else None      # row t of B
        await step(dut, a_vec, b_vec)
        if t == pause_at:
            for _ in range(3):
                await step(dut, [99] * n, [-99] * n, en=0)
    return read_acc(dut)


def check(got, want, what):
    assert np.array_equal(got, want), f"{what}\nexpected C:\n{want}\ngot C:\n{got}\nwrong spots (True = wrong):\n{got != want}"


# ---------------- tests ----------------

@cocotb.test()
async def test_reset(dut):
    await setup(dut)
    await ReadOnly()
    check(read_acc(dut), np.zeros((get_n(dut),) * 2, dtype=np.int64), "after reset")


@cocotb.test()
async def test_identity(dut):
    """A x I == A."""
    await setup(dut)
    n = get_n(dut)
    A = np.arange(1, n * n + 1, dtype=np.int64).reshape(n, n)
    check(await run_matmul(dut, A, np.eye(n, dtype=np.int64)), A, "A x identity should equal A")


@cocotb.test()
async def test_small_example(dut):
    """The worked 2x2 example (top-left corner), padded out to N x N with zeros."""
    await setup(dut)
    n = get_n(dut)
    A = np.zeros((n, n), dtype=np.int64)
    B = np.zeros((n, n), dtype=np.int64)
    A[:2, :2] = [[1, 2], [3, 4]]
    B[:2, :2] = [[5, 6], [7, 8]]
    got = await run_matmul(dut, A, B)
    check(got, A @ B, "the 2x2 example: top-left should be [[19, 22], [43, 50]]")


@cocotb.test()
async def test_square_random(dut):
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(11)
    for trial in range(5):
        A = rng.integers(-128, 128, (n, n), dtype=np.int64)
        B = rng.integers(-128, 128, (n, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"trial {trial}")


@cocotb.test()
async def test_long_k(dut):
    """K = 1, 7, 64 (64 is the first layer of the digit net)."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(12)
    for k_len in [1, 7, 64]:
        A = rng.integers(-128, 128, (n, k_len), dtype=np.int64)
        B = rng.integers(-128, 128, (k_len, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"K = {k_len}")


@cocotb.test()
async def test_back_to_back(dut):
    """Two matmuls in a row: nothing from the first may leak into the second."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(13)
    A1, B1, A2, B2 = (rng.integers(-128, 128, (n, n), dtype=np.int64) for _ in range(4))
    check(await run_matmul(dut, A1, B1), A1 @ B1, "first matmul")
    check(await run_matmul(dut, A2, B2), A2 @ B2, "second matmul (leftovers from the first?)")


@cocotb.test()
async def test_extremes(dut):
    await setup(dut)
    n = get_n(dut)
    A = np.full((n, 64), -128, dtype=np.int64)
    B = np.full((64, n), -128, dtype=np.int64)
    check(await run_matmul(dut, A, B), A @ B, "all -128, K = 64")


@cocotb.test()
async def test_enable_pause(dut):
    """Pausing with en=0 must freeze the skews AND the array together."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(14)
    A = rng.integers(-128, 128, (n, 8), dtype=np.int64)
    B = rng.integers(-128, 128, (8, n), dtype=np.int64)
    check(await run_matmul(dut, A, B, pause_at=3), A @ B, "paused 3 ticks at t=3 (is en wired to the skews too?)")
