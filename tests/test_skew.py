"""Tests for skew (lane k delayed by k clock ticks).

What "lane k is delayed by k ticks" means here:
the value the array SEES on lane k at a clock edge is what was on in_flat lane k
k edges earlier (counting only edges where en was 1). Lane 0 is a plain wire.

So these tests check out_flat just BEFORE each rising edge, which is the moment
the array reads it.
"""
import random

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


def read_lanes(dut):
    n = get_n(dut)
    bits = dut.out_flat.value
    assert bits.is_resolvable, (
        "out_flat has x or z bits. z = a lane connected to nothing, "
        f"x = a register never reset or a wire driven twice. out_flat = {bits}"
    )
    raw = bits.to_unsigned()
    lanes = []
    for k in range(n):
        v = (raw >> (k * 8)) & 0xFF
        lanes.append(v - 256 if v & 0x80 else v)
    return lanes


class Model:
    """Python version of the skew: remembers every input that was accepted (en=1)."""

    def __init__(self, n):
        self.n = n
        self.accepted = []

    def expected(self, current):
        out = [current[0]]
        for k in range(1, self.n):
            out.append(self.accepted[-k][k] if len(self.accepted) >= k else 0)
        return out

    def clock(self, current, en):
        if en:
            self.accepted.append(list(current))

    def reset(self):
        self.accepted = []


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.en.value = 0
    dut.in_flat.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def drive_and_check(dut, model, lanes, en=1, what=""):
    """Drive lanes on the falling edge, check out_flat before the rising edge, then clock."""
    await FallingEdge(dut.clk)
    dut.en.value = en
    dut.in_flat.value = pack(lanes)
    await ReadOnly()
    want = model.expected(lanes)
    got = read_lanes(dut)
    assert got == want, f"{what}\ninputs now : {lanes}\nexpected out: {want}\ngot out     : {got}"
    await RisingEdge(dut.clk)
    model.clock(lanes, en)


# ---------------- tests ----------------

@cocotb.test()
async def test_reset(dut):
    """After reset, delayed lanes are 0 (lane 0 just follows its input, which is 0)."""
    await setup(dut)
    await ReadOnly()
    assert read_lanes(dut) == [0] * get_n(dut)


@cocotb.test()
async def test_lane0_is_a_wire(dut):
    """Lane 0 changes immediately, without waiting for a clock edge."""
    await setup(dut)
    n = get_n(dut)
    await FallingEdge(dut.clk)
    dut.en.value = 1
    dut.in_flat.value = pack([42] + [0] * (n - 1))
    await ReadOnly()
    assert read_lanes(dut)[0] == 42, "lane 0 should be a plain wire (no register)"


@cocotb.test()
async def test_single_pulse(dut):
    """Put a 1 on every lane for one tick: lane k should show it exactly k ticks later."""
    await setup(dut)
    n = get_n(dut)
    model = Model(n)
    await drive_and_check(dut, model, [k + 1 for k in range(n)], what="tick 0 (the pulse)")
    for t in range(1, n + 2):
        await drive_and_check(dut, model, [0] * n, what=f"tick {t} after the pulse")


@cocotb.test()
async def test_staircase(dut):
    """Feed rows of a matrix: output must be exactly the staircase the array tests used."""
    await setup(dut)
    n = get_n(dut)
    model = Model(n)
    rows = [[10 * t + k for k in range(n)] for t in range(n)]       # row t, lane k
    for t in range(n + n - 1):
        lanes = rows[t] if t < n else [0] * n
        await drive_and_check(dut, model, lanes, what=f"tick {t}")


@cocotb.test()
async def test_random(dut):
    """500 random ticks of random int8 values, negative numbers included."""
    await setup(dut)
    n = get_n(dut)
    model = Model(n)
    rng = random.Random(5)
    for t in range(500):
        lanes = [rng.randint(-128, 127) for _ in range(n)]
        await drive_and_check(dut, model, lanes, what=f"tick {t}")


@cocotb.test()
async def test_enable_pause(dut):
    """With en=0 the delayed lanes freeze, then carry on as if the pause never happened."""
    await setup(dut)
    n = get_n(dut)
    model = Model(n)
    rng = random.Random(6)
    for t in range(60):
        en = 0 if (t % 7) in (3, 4) else 1
        lanes = [rng.randint(-128, 127) for _ in range(n)]
        await drive_and_check(dut, model, lanes, en=en, what=f"tick {t} (en={en})")


@cocotb.test()
async def test_reset_midway(dut):
    """rst in the middle wipes every register."""
    await setup(dut)
    n = get_n(dut)
    model = Model(n)
    for t in range(n + 1):
        await drive_and_check(dut, model, [77] * n, what=f"filling, tick {t}")
    await FallingEdge(dut.clk)
    dut.rst.value = 1
    dut.en.value = 0          # so the edge after reset doesn't sneak a value in
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    model.reset()
    for t in range(n + 1):
        await drive_and_check(dut, model, [0] * n, what=f"after reset, tick {t}")
