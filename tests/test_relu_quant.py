"""Tests for relu_quant: y = clip(relu(x) >> shift, 0..127).

relu_quant is combinational, so there is no clock: each check sets x and shift,
waits 1 ns for the logic to settle, then reads y.
"""
import random

import cocotb
from cocotb.triggers import Timer


def model(x, shift):
    """The Python golden model. The hardware must match this bit for bit."""
    return min(max(x, 0) >> shift, 127)


async def check(dut, x, shift):
    dut.x.value = x
    dut.shift.value = shift
    await Timer(1, unit="ns")
    bits = dut.y.value
    assert bits.is_resolvable, f"y has x or z bits (not assigned?): y = {bits}"
    got = bits.to_signed()
    want = model(x, shift)
    assert got == want, f"x = {x}, shift = {shift}: expected y = {want}, got {got}"
    assert 0 <= got <= 127, f"y must always be 0..127, got {got}"


@cocotb.test()
async def test_negatives_become_zero(dut):
    """ReLU: every negative sum gives 0, whatever the shift."""
    for x in [-1, -2, -16, -127, -128, -129, -5000, -(2**31)]:
        for shift in [0, 1, 5, 31]:
            await check(dut, x, shift)


@cocotb.test()
async def test_passthrough(dut):
    """shift = 0 and x already in 0..127: y == x."""
    for x in range(0, 128):
        await check(dut, x, 0)


@cocotb.test()
async def test_clip(dut):
    """Anything that is still above 127 after the shift is capped at 127."""
    for x in [128, 129, 255, 256, 1000, 30000, 2**31 - 1]:
        await check(dut, x, 0)
    await check(dut, 9000, 5)          # 9000 >> 5 = 281 -> 127


@cocotb.test()
async def test_rounds_down(dut):
    """Shifting drops the low bits, so it always rounds down."""
    for x, shift in [(15, 4), (16, 4), (31, 4), (32, 4), (3000, 5), (1, 1), (3, 1)]:
        await check(dut, x, shift)


@cocotb.test()
async def test_clip_boundary(dut):
    """Right at the edge: just under, exactly at, and just over 127 after the shift."""
    for shift in [0, 1, 4, 5, 10, 20]:
        edge = 127 << shift                       # smallest x that gives exactly 127
        for x in [edge - 1, edge, edge + (1 << shift) - 1, edge + (1 << shift), edge + (1 << shift) + 1]:
            if x < 2**31:
                await check(dut, x, shift)


@cocotb.test()
async def test_big_values_not_cut_early(dut):
    """Sums whose low 8 bits look small but are really huge must clip to 127, not wrap."""
    for x in [256, 300, 512 + 5, 65536, 2**24 + 3]:   # e.g. 300 in 8 bits would look like 44
        await check(dut, x, 0)
        await check(dut, x, 1)


@cocotb.test()
async def test_extremes(dut):
    """The biggest and most negative 32-bit sums, with the smallest and biggest shifts."""
    for x in [2**31 - 1, -(2**31), 0]:
        for shift in [0, 1, 16, 30, 31]:
            await check(dut, x, shift)


@cocotb.test()
async def test_every_shift(dut):
    """Each shift amount 0..31 on a few values."""
    for shift in range(32):
        for x in [0, 1, 127, 4100, 123456, 2**31 - 1, -42]:
            await check(dut, x, shift)


@cocotb.test()
async def test_random(dut):
    """5000 random sums of all sizes, with random shifts."""
    rng = random.Random(21)
    for _ in range(5000):
        bits = rng.randint(1, 32)
        x = rng.randint(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
        await check(dut, x, rng.randint(0, 31))
