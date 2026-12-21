"""Tests for register8 (8-bit register with reset and load enable)."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.en.value = 0
    dut.d.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, d=0, en=1, rst=0):
    """Drive inputs on the falling edge, clock once, wait for outputs to settle."""
    await FallingEdge(dut.clk)
    dut.rst.value = rst
    dut.en.value = en
    dut.d.value = d
    await RisingEdge(dut.clk)
    await ReadOnly()


def q(dut):
    bits = dut.q.value
    assert bits.is_resolvable, f"q has x or z bits (never reset? not assigned?): q = {bits}"
    return bits.to_unsigned()


@cocotb.test()
async def test_reset(dut):
    """After reset, q is 0."""
    await setup(dut)
    await ReadOnly()
    assert q(dut) == 0


@cocotb.test()
async def test_load(dut):
    """With en=1, q takes d on the clock edge."""
    await setup(dut)
    for v in [0x5A, 0xFF, 0x00, 0x81]:
        await step(dut, d=v)
        assert q(dut) == v, f"loaded {v:#04x}, q = {q(dut):#04x}"


@cocotb.test()
async def test_hold(dut):
    """With en=0, q keeps its value even when d changes."""
    await setup(dut)
    await step(dut, d=0x42)
    for v in [0x00, 0xFF, 0x13]:
        await step(dut, d=v, en=0)
        assert q(dut) == 0x42, f"en=0 should hold 0x42, got {q(dut):#04x}"


@cocotb.test()
async def test_is_a_register_not_a_wire(dut):
    """q must NOT change between clock edges, only on them."""
    await setup(dut)
    await step(dut, d=0x11)
    await FallingEdge(dut.clk)
    dut.en.value = 1
    dut.d.value = 0x99
    await ReadOnly()
    assert q(dut) == 0x11, "q changed before the clock edge: is it a wire instead of a register?"
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert q(dut) == 0x99


@cocotb.test()
async def test_rst_beats_en(dut):
    """rst=1 with en=1: q goes to 0, d is ignored."""
    await setup(dut)
    await step(dut, d=0x77)
    await step(dut, d=0x55, en=1, rst=1)
    assert q(dut) == 0, f"rst should win over en, got {q(dut):#04x}"


@cocotb.test()
async def test_random(dut):
    """300 random ticks with en flipping on and off, checked against a Python model."""
    await setup(dut)
    rng = random.Random(8)
    model = 0
    for t in range(300):
        d, en = rng.randint(0, 255), rng.random() < 0.7
        await step(dut, d=d, en=int(en))
        if en:
            model = d
        assert q(dut) == model, f"tick {t}: d={d:#04x} en={int(en)}, expected q={model:#04x}, got {q(dut):#04x}"
