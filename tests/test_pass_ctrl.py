"""Tests for pass_ctrl: the FSM that runs one pass (clear -> feed K -> drain -> done).

Every test drives the inputs just after a falling edge and reads the outputs just
after the next rising edge (ReadOnly), the same way layer_unit would see them.
"Cycle 0" is the first rising edge where start = 1 was seen, so cycle 0 should
already show the CLEAR state.

The expected outputs for a pass of length K come from model(K, N):
    cycle 0                       CLEAR   clear=1 en=1
    cycles 1 .. K                 FEED    en=1 feed=1, k_idx = 0 .. K-1
    next 2*(N-1) cycles           DRAIN   en=1
    next cycle                    DONE    done=1
    after that                    IDLE    everything 0
"""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

OUTS = ["clear", "en", "feed", "busy", "done"]


def state(name, clear=0, en=0, feed=0, busy=0, done=0, k=None):
    return dict(name=name, clear=clear, en=en, feed=feed, busy=busy, done=done, k=k)


IDLE = state("IDLE")


def model(K, n):
    """What every cycle of one pass should look like, starting at the CLEAR cycle."""
    t = [state("CLEAR", clear=1, en=1, busy=1)]
    t += [state("FEED", en=1, feed=1, busy=1, k=i) for i in range(K)]
    t += [state("DRAIN", en=1, busy=1) for _ in range(2 * (n - 1))]
    t += [state("DONE", done=1)]
    return t


def get_n(dut):
    return int(dut.N.value)


def max_k(dut):
    return (1 << len(dut.k_len)) - 1


def sample(dut):
    got = {}
    for name in OUTS + ["k_idx"]:
        bits = getattr(dut, name).value
        assert bits.is_resolvable, (
            f"{name} has x or z bits (not assigned yet, or a register never reset?): {bits}"
        )
        got[name] = bits.to_unsigned() if hasattr(bits, "to_unsigned") else int(bits)
    return got


async def start_clock(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset(dut)


async def reset(dut):
    await FallingEdge(dut.clk)
    dut.rst.value = 1
    dut.start.value = 0
    dut.k_len.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0


async def run(dut, cycles, inputs):
    """Run some cycles. inputs[i] = {signal: value} is set just before rising edge i
    (and stays set until changed). Returns the outputs seen after each rising edge."""
    seen = []
    for i in range(cycles):
        await FallingEdge(dut.clk)
        for name, value in inputs.get(i, {}).items():
            getattr(dut, name).value = value
        await RisingEdge(dut.clk)
        await ReadOnly()
        seen.append(sample(dut))
    return seen


def check(seen, want, what, first=0):
    """Compare what the FSM did with the expected cycles, starting at seen[first]."""
    for i, w in enumerate(want):
        g = seen[first + i]
        step = "" if w["k"] is None else f" step {w['k']}"
        for name in OUTS:
            assert g[name] == w[name], (
                f"{what}: cycle {first + i} should be {w['name']}{step}, "
                f"but {name} = {g[name]} (expected {w[name]})"
            )
        if w["k"] is not None:
            assert g["k_idx"] == w["k"], (
                f"{what}: cycle {first + i} is FEED step {w['k']}, "
                f"so k_idx should be {w['k']}, got {g['k_idx']}"
            )


def start_at(cycle, K):
    """A 1-cycle start pulse seen at rising edge `cycle`."""
    return {cycle: {"start": 1, "k_len": K}, cycle + 1: {"start": 0}}


@cocotb.test()
async def test_reset_idle(dut):
    """After reset, with no start, every output stays 0."""
    await start_clock(dut)
    seen = await run(dut, 6, {})
    check(seen, [IDLE] * 6, "idle after reset")


@cocotb.test()
async def test_one_pass_k3(dut):
    """One pass with K = 3: every cycle of CLEAR, FEED, DRAIN, DONE, then back to IDLE."""
    n = get_n(dut)
    await start_clock(dut)
    want = model(3, n) + [IDLE] * 3
    seen = await run(dut, len(want), start_at(0, 3))
    check(seen, want, "K = 3")


@cocotb.test()
async def test_k1(dut):
    """The shortest pass: K = 1 (exactly one FEED cycle, k_idx 0)."""
    n = get_n(dut)
    await start_clock(dut)
    want = model(1, n) + [IDLE] * 2
    seen = await run(dut, len(want), start_at(0, 1))
    check(seen, want, "K = 1")


@cocotb.test()
async def test_gesture_lengths(dut):
    """The K values your gesture net uses: 15 (conv1), 40 (conv2), 144 (fc)."""
    n = get_n(dut)
    await start_clock(dut)
    for K in [15, 40, 144]:
        await reset(dut)
        want = model(K, n) + [IDLE] * 2
        seen = await run(dut, len(want), start_at(0, K))
        check(seen, want, f"K = {K}")


@cocotb.test()
async def test_start_ignored_while_busy(dut):
    """A second start (with a different k_len) in the middle of a pass changes nothing."""
    n = get_n(dut)
    await start_clock(dut)
    want = model(10, n) + [IDLE] * 2
    inputs = start_at(0, 10)
    inputs.update({4: {"start": 1, "k_len": 3}, 5: {"start": 0}})   # during FEED
    inputs.update({13: {"start": 1, "k_len": 2}, 14: {"start": 0}})  # during DRAIN
    seen = await run(dut, len(want), inputs)
    check(seen, want, "start while busy")


@cocotb.test()
async def test_k_len_saved(dut):
    """k_len changing during a pass (without start) doesn't change its length."""
    n = get_n(dut)
    await start_clock(dut)
    want = model(6, n) + [IDLE] * 2
    inputs = {0: {"start": 1, "k_len": 6}, 1: {"start": 0, "k_len": 1}, 3: {"k_len": 200}}
    seen = await run(dut, len(want), inputs)
    check(seen, want, "k_len changed mid-pass")


@cocotb.test()
async def test_back_to_back(dut):
    """start during the DONE cycle: the next pass begins right away (no IDLE gap)."""
    n = get_n(dut)
    await start_clock(dut)
    first, second = model(5, n), model(2, n)
    d = len(first) - 1  # the DONE cycle of the first pass
    inputs = start_at(0, 5)
    inputs.update(start_at(d + 1, 2))
    want = first + second + [IDLE] * 2
    seen = await run(dut, len(want), inputs)
    check(seen, want, "back-to-back passes")


@cocotb.test()
async def test_reset_mid_pass(dut):
    """rst in the middle of a pass goes straight to IDLE, and a new pass works after."""
    n = get_n(dut)
    await start_clock(dut)
    inputs = start_at(0, 10)
    inputs.update({5: {"rst": 1}, 6: {"rst": 0}})
    inputs.update(start_at(8, 2))
    want = model(2, n) + [IDLE] * 2
    seen = await run(dut, 8 + len(want), inputs)
    check(seen, [IDLE] * 3, "reset mid-pass", first=5)
    check(seen, want, "pass after reset", first=8)


@cocotb.test()
async def test_random_k(dut):
    """40 passes with random K (1 .. the biggest k_len fits), each against the model."""
    n = get_n(dut)
    rng = random.Random(7)
    top = max_k(dut)
    await start_clock(dut)
    for _ in range(40):
        K = rng.choice([1, 2, top, rng.randint(1, top)])
        await reset(dut)
        want = model(K, n) + [IDLE]
        seen = await run(dut, len(want), start_at(0, K))
        check(seen, want, f"random K = {K}")
