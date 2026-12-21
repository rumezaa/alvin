"""Tests for mac_pe (one multiply-accumulate processing element).

Timing pattern used by every test (see step()):
  - change inputs on the FALLING edge of the clock (middle of the cycle, nice and safe)
  - the PE does its work on the next RISING edge
  - then wait for ReadOnly() so the outputs have settled, and check them
"""
import random

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge


async def setup(dut):
    """Start a clock and hold reset for 2 ticks. Every test starts with this."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.clear.value = 0
    dut.en.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a=0, b=0, en=1, clear=0, rst=0):
    """Drive the inputs, let ONE rising edge happen, then wait until outputs settle."""
    await FallingEdge(dut.clk)
    dut.rst.value = rst
    dut.clear.value = clear
    dut.en.value = en
    dut.a_in.value = a
    dut.b_in.value = b
    await RisingEdge(dut.clk)
    await ReadOnly()


def acc(dut):
    return dut.acc.value.to_signed()


def a_out(dut):
    return dut.a_out.value.to_signed()


def b_out(dut):
    return dut.b_out.value.to_signed()


# ---------------- tests ----------------

@cocotb.test()
async def test_reset(dut):
    """After reset, acc and the pass-through outputs are all 0."""
    await setup(dut)
    await ReadOnly()   # wait until signals settle before reading them
    assert acc(dut) == 0, f"acc should be 0, got {acc(dut)}"
    assert a_out(dut) == 0
    assert b_out(dut) == 0


@cocotb.test()
async def test_single_multiply(dut):
    """One a*b: acc == a*b."""
    await setup(dut)
    await step(dut, a=3, b=4)
    assert acc(dut) == 12, f"3*4 should be 12, got {acc(dut)}"


@cocotb.test()
async def test_negative(dut):
    """Signs work: every combination of positive and negative."""
    await setup(dut)
    for a, b in [(5, -3), (-5, 3), (-5, -3), (0, -7)]:
        await step(dut, clear=1)                 # fresh start for each pair
        await step(dut, a=a, b=b)
        assert acc(dut) == a * b, f"{a}*{b} should be {a*b}, got {acc(dut)}"


@cocotb.test()
async def test_dot_product(dut):
    """Feed 8 pairs in a row: acc == dot product (checked with numpy)."""
    await setup(dut)
    a_vals = [1, 2, 3, -4, 5, 6, -7, 8]
    b_vals = [10, -20, 30, 40, -50, 60, 70, -80]
    for a, b in zip(a_vals, b_vals):
        await step(dut, a=a, b=b)
    expected = int(np.dot(np.array(a_vals, dtype=np.int64), np.array(b_vals, dtype=np.int64)))
    assert acc(dut) == expected, f"dot product should be {expected}, got {acc(dut)}"


@cocotb.test()
async def test_clear(dut):
    """clear zeroes acc, the pass-throughs HOLD, and clear beats en."""
    await setup(dut)
    for a, b in [(3, 4), (5, 6), (7, 8)]:
        await step(dut, a=a, b=b)
    assert acc(dut) == 3*4 + 5*6 + 7*8

    # clear=1 AND en=1 with new inputs: clear has priority, so nothing gets passed through
    await step(dut, a=100, b=-100, en=1, clear=1)
    assert acc(dut) == 0, f"clear should zero acc, got {acc(dut)}"
    assert a_out(dut) == 7, f"a_out should hold 7 during clear, got {a_out(dut)}"
    assert b_out(dut) == 8, f"b_out should hold 8 during clear, got {b_out(dut)}"

    # after clear, accumulating starts again from 0
    await step(dut, a=2, b=9)
    assert acc(dut) == 18, f"after clear, 2*9 should give 18, got {acc(dut)}"


@cocotb.test()
async def test_rst_beats_everything(dut):
    """rst=1 with clear=1 and en=1: everything goes to 0."""
    await setup(dut)
    await step(dut, a=9, b=9)
    await step(dut, a=50, b=50, en=1, clear=1, rst=1)
    assert acc(dut) == 0
    assert a_out(dut) == 0, f"rst should zero a_out, got {a_out(dut)}"
    assert b_out(dut) == 0, f"rst should zero b_out, got {b_out(dut)}"


@cocotb.test()
async def test_enable_low(dut):
    """With en=0, nothing changes even though the inputs change."""
    await setup(dut)
    await step(dut, a=6, b=-7)
    held = (acc(dut), a_out(dut), b_out(dut))
    assert held == (-42, 6, -7)

    for a, b in [(1, 1), (-128, 127), (55, 66)]:
        await step(dut, a=a, b=b, en=0)
        now = (acc(dut), a_out(dut), b_out(dut))
        assert now == held, f"en=0 should hold (acc, a_out, b_out) = {held}, got {now}"


@cocotb.test()
async def test_pass_through(dut):
    """a_out/b_out show what a_in/b_in were ONE tick earlier, not right now."""
    await setup(dut)
    await step(dut, a=7, b=-9)
    assert (a_out(dut), b_out(dut)) == (7, -9)

    # Change the inputs, but look BEFORE the next rising edge: outputs still show the old values
    await FallingEdge(dut.clk)
    dut.a_in.value = 11
    dut.b_in.value = 13
    await ReadOnly()
    assert (a_out(dut), b_out(dut)) == (7, -9), "outputs changed before the clock edge (acting like a wire, not a register?)"

    # After the rising edge they catch up
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert (a_out(dut), b_out(dut)) == (11, 13)

    # A stream of values: after each edge, the output equals what went in just before it
    for v in [-1, 0, 127, -128, 42]:
        await step(dut, a=v, b=-v if v != -128 else 127)
        assert a_out(dut) == v


@cocotb.test()
async def test_random(dut):
    """1000 random int8 pairs, acc checked against Python after every tick."""
    seed = random.randrange(1_000_000)
    dut._log.info(f"random seed = {seed} (put it in random.seed() to replay a failure)")
    rng = random.Random(seed)

    await setup(dut)
    expected = 0
    for i in range(1000):
        a = rng.randint(-128, 127)
        b = rng.randint(-128, 127)
        await step(dut, a=a, b=b)
        expected += a * b
        assert acc(dut) == expected, f"pair #{i}: {a}*{b}, expected acc {expected}, got {acc(dut)}"


@cocotb.test()
async def test_extremes(dut):
    """The biggest products: -128*-128 (most positive) and -128*127 (most negative)."""
    await setup(dut)
    for i in range(1, 1001):
        await step(dut, a=-128, b=-128)
        assert acc(dut) == 16384 * i, f"after {i} ticks expected {16384*i}, got {acc(dut)}"

    await step(dut, clear=1)
    for i in range(1, 1001):
        await step(dut, a=-128, b=127)
        assert acc(dut) == -16256 * i, f"after {i} ticks expected {-16256*i}, got {acc(dut)}"
