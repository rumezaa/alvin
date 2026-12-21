"""Tests for layer_unit (matmul_unit + relu_quant on every accumulator).

Checks both outputs: acc_all must equal A @ B, and q_all must equal
min(max(A @ B, 0) >> shift, 127) element by element.
"""
import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge, Timer


def get_n(dut):
    return int(dut.N.value)


def pack(values, width=8):
    mask = (1 << width) - 1
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & mask) << (k * width)
    return out


def unpack(bits, n, width, name):
    assert bits.is_resolvable, (
        f"{name} has x or z bits, so something isn't driven.\n"
        f"z = connected to nothing, x = driven twice or never set.\n{name} = {bits}"
    )
    raw = bits.to_unsigned()
    mask = (1 << width) - 1
    top = 1 << (width - 1)
    m = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            w = (raw >> ((i * n + j) * width)) & mask
            m[i, j] = w - (1 << width) if w & top else w
    return m


def quant(c, shift):
    return np.minimum(np.maximum(c, 0) >> shift, 127)


async def setup(dut):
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


async def step(dut, a_vec=None, b_vec=None, en=1, clear=0):
    n = get_n(dut)
    await FallingEdge(dut.clk)
    dut.clear.value = clear
    dut.en.value = en
    dut.a_col.value = pack(a_vec if a_vec is not None else [0] * n)
    dut.b_row.value = pack(b_vec if b_vec is not None else [0] * n)
    await RisingEdge(dut.clk)
    await ReadOnly()


async def run_layer(dut, A, B, shift):
    """Run one pass and return (raw sums, int8 results)."""
    n = get_n(dut)
    k_len = A.shape[1]
    await FallingEdge(dut.clk)
    dut.shift.value = shift
    await step(dut, clear=1)
    for t in range(k_len + 2 * (n - 1)):
        await step(dut, A[:, t] if t < k_len else None, B[t, :] if t < k_len else None)
    return unpack(dut.acc_all.value, n, 32, "acc_all"), unpack(dut.q_all.value, n, 8, "q_all")


def check(got, want, what):
    assert np.array_equal(got, want), f"{what}\nexpected:\n{want}\ngot:\n{got}\nwrong spots (True = wrong):\n{got != want}"


async def run_and_check(dut, A, B, shift, what):
    acc, q = await run_layer(dut, A, B, shift)
    C = A @ B
    check(acc, C, f"{what}: raw sums (acc_all)")
    check(q, quant(C, shift), f"{what}: int8 results (q_all), shift = {shift}")


# ---------------- tests ----------------

@cocotb.test()
async def test_reset(dut):
    await setup(dut)
    await ReadOnly()
    n = get_n(dut)
    zero = np.zeros((n, n), dtype=np.int64)
    check(unpack(dut.acc_all.value, n, 32, "acc_all"), zero, "acc_all after reset")
    check(unpack(dut.q_all.value, n, 8, "q_all"), zero, "q_all after reset")


@cocotb.test()
async def test_worked_example(dut):
    """The 3-input, 2-neuron example: sums 4100 and -3950, shift 5 -> 127 and 0."""
    await setup(dut)
    n = get_n(dut)
    A = np.zeros((n, 3), dtype=np.int64)
    B = np.zeros((3, n), dtype=np.int64)
    A[0] = [100, 50, 80]
    B[:, 0] = [30, -10, 20]
    B[:, 1] = [-40, 25, -15]
    acc, q = await run_layer(dut, A, B, 5)
    assert acc[0, 0] == 4100 and acc[0, 1] == -3950, f"raw sums should be 4100, -3950, got {acc[0, :2]}"
    assert q[0, 0] == 127 and q[0, 1] == 0, f"int8 results should be 127, 0, got {q[0, :2]}"
    check(q, quant(A @ B, 5), "whole q_all")


@cocotb.test()
async def test_relu_kills_negatives(dut):
    """A product that is negative everywhere: every q is 0, raw sums stay negative."""
    await setup(dut)
    n = get_n(dut)
    A = np.full((n, 8), 10, dtype=np.int64)
    B = np.full((8, n), -10, dtype=np.int64)
    await run_and_check(dut, A, B, 0, "all negative")


@cocotb.test()
async def test_random_layers(dut):
    """Random layer-sized passes (K = 64 and 16) with realistic shifts."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(31)
    for k_len, shift in [(64, 9), (64, 12), (16, 6), (16, 4), (64, 0)]:
        A = rng.integers(0, 128, (n, k_len), dtype=np.int64)       # activations are 0..127
        B = rng.integers(-128, 128, (k_len, n), dtype=np.int64)
        await run_and_check(dut, A, B, shift, f"K = {k_len}")


@cocotb.test()
async def test_every_slot_wired(dut):
    """Each PE gets a different, easy-to-spot value, so a crossed slice shows up."""
    await setup(dut)
    n = get_n(dut)
    A = np.eye(n, dtype=np.int64)
    B = np.arange(1, n * n + 1, dtype=np.int64).reshape(n, n) * 3     # C = B, all distinct
    await run_and_check(dut, A, B, 0, "identity times distinct values")
    await run_and_check(dut, A, B, 1, "same, shift 1")


@cocotb.test()
async def test_shift_is_live(dut):
    """relu_quant is combinational: changing shift after a run changes q_all right away."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(32)
    A = rng.integers(0, 128, (n, 64), dtype=np.int64)
    B = rng.integers(-128, 128, (64, n), dtype=np.int64)
    acc, _ = await run_layer(dut, A, B, 0)
    for shift in [0, 3, 8, 12, 20, 31]:
        await Timer(1, unit="ns")
        dut.shift.value = shift
        await Timer(1, unit="ns")
        check(unpack(dut.q_all.value, n, 8, "q_all"), quant(acc, shift), f"shift changed to {shift}")


@cocotb.test()
async def test_back_to_back(dut):
    """Two passes with different shifts, like layer 1 then layer 2."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(33)
    A1 = rng.integers(0, 128, (n, 64), dtype=np.int64)
    B1 = rng.integers(-128, 128, (64, n), dtype=np.int64)
    A2 = rng.integers(0, 128, (n, 16), dtype=np.int64)
    B2 = rng.integers(-128, 128, (16, n), dtype=np.int64)
    await run_and_check(dut, A1, B1, 10, "layer-1-like pass")
    await run_and_check(dut, A2, B2, 7, "layer-2-like pass")
