"""Tests for wave_pe (a mac_pe that starts a new sum when the `first` flag arrives).

Same timing pattern as test_mac_pe.py (see step()):
  - change inputs on the FALLING edge of the clock
  - the PE does its work on the next RISING edge
  - then wait for ReadOnly() so the outputs have settled, and check them

What wave_pe must do on each rising edge (rst first, then en):
  rst:              everything -> 0
  en and first_in:  result <- acc (the sum that just finished), acc <- a*b (new sum)
  en, no first_in:  acc <- acc + a*b
  en (either way):  a_out <- a_in, b_out <- b_in, first_out <- first_in
  en = 0:           hold everything
"""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

PORTS = ("first_out", "a_out", "b_out", "acc", "result")


async def setup(dut):
    """Start a clock and hold reset for 2 ticks. Every test starts with this."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.en.value = 0
    dut.first_in.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a=0, b=0, first=0, en=1, rst=0):
    """Drive the inputs, let ONE rising edge happen, then wait until outputs settle."""
    await FallingEdge(dut.clk)
    dut.rst.value = rst
    dut.en.value = en
    dut.first_in.value = first
    dut.a_in.value = a
    dut.b_in.value = b
    await RisingEdge(dut.clk)
    await ReadOnly()


def get(dut, name):
    sig = getattr(dut, name).value
    assert sig.is_resolvable, f"{name} has x or z bits ({sig}): is it set in every branch?"
    return int(sig) if name == "first_out" else sig.to_signed()  # 1 bit: plain 0/1


def snapshot(dut):
    return {p: get(dut, p) for p in PORTS}


def rand8():
    return random.randint(-128, 127)


# ---------------- tests ----------------


@cocotb.test()
async def test_reset(dut):
    """After reset every output is 0, result included."""
    await setup(dut)
    await ReadOnly()
    for p in PORTS:
        assert get(dut, p) == 0, f"{p} should be 0 after reset, got {get(dut, p)}"


@cocotb.test()
async def test_first_starts_new_sum(dut):
    """first=1 saves the old sum into result and starts acc from a*b."""
    await setup(dut)
    await step(dut, a=3, b=4, first=1)
    assert get(dut, "acc") == 12, f"new sum should start at 3*4 = 12, got {get(dut, 'acc')}"
    assert get(dut, "result") == 0, "result should be the old acc (0 after reset)"
    await step(dut, a=2, b=5)
    assert get(dut, "acc") == 22, f"12 + 2*5 = 22, got {get(dut, 'acc')}"
    assert get(dut, "result") == 0, "result must not change without first"
    await step(dut, a=1, b=1, first=1)
    assert get(dut, "result") == 22, (
        f"first should save the finished sum 22 into result, got {get(dut, 'result')}"
    )
    assert get(dut, "acc") == 1, (
        f"first should start a NEW sum: acc = 1*1 = 1, got {get(dut, 'acc')} "
        "(if you got 23, acc kept adding instead of starting over)"
    )


@cocotb.test()
async def test_result_is_old_acc(dut):
    """result gets acc from BEFORE this tick's product, not acc + a*b."""
    await setup(dut)
    await step(dut, a=10, b=10, first=1)
    await step(dut, a=7, b=3, first=1)
    assert get(dut, "result") == 100, (
        f"result should be 100 (the finished sum), got {get(dut, 'result')} "
        "(121 would mean the new pair 7*3 was added into the old sum)"
    )
    assert get(dut, "acc") == 21


@cocotb.test()
async def test_negative(dut):
    """Signed products on both sides of a boundary."""
    await setup(dut)
    pairs = [(-5, 3), (4, -6), (-7, -8)]
    for i, (a, b) in enumerate(pairs):
        await step(dut, a=a, b=b, first=int(i == 0))
    await step(dut, a=-1, b=9, first=1)
    want = sum(a * b for a, b in pairs)
    assert get(dut, "result") == want, f"result should be {want}, got {get(dut, 'result')}"
    assert get(dut, "acc") == -9


@cocotb.test()
async def test_length_one_sums(dut):
    """first on every tick: each sum is one product, result is the previous product."""
    await setup(dut)
    prev = 0
    for _ in range(50):
        a, b = rand8(), rand8()
        await step(dut, a=a, b=b, first=1)
        assert get(dut, "result") == prev, f"result should be {prev}, got {get(dut, 'result')}"
        assert get(dut, "acc") == a * b, f"acc should be {a * b}, got {get(dut, 'acc')}"
        prev = a * b


@cocotb.test()
async def test_back_to_back_random(dut):
    """200 sums of random length (1..20), no gaps between them, compared with Python."""
    await setup(dut)
    random.seed(1)
    finished = 0  # the sum that result should show (0 before the first boundary)
    for _ in range(200):
        n = random.randint(1, 20)
        running = 0
        for k in range(n):
            a, b = rand8(), rand8()
            await step(dut, a=a, b=b, first=int(k == 0))
            running += a * b
            assert get(dut, "acc") == running, f"acc should be {running}, got {get(dut, 'acc')}"
            assert get(dut, "result") == finished, (
                f"result should hold {finished} until the next first, got {get(dut, 'result')}"
            )
        finished = running


@cocotb.test()
async def test_enable_low_holds(dut):
    """en=0 freezes everything, even if first_in=1 and the data changes."""
    await setup(dut)
    await step(dut, a=6, b=7, first=1)
    await step(dut, a=-3, b=2)
    before = snapshot(dut)
    for _ in range(5):
        await step(dut, a=rand8(), b=rand8(), first=1, en=0)
        now = snapshot(dut)
        assert now == before, f"en=0 should hold everything: was {before}, now {now}"
    await step(dut, a=1, b=1)
    assert get(dut, "acc") == 6 * 7 - 3 * 2 + 1, "after en comes back, the sum should carry on"


@cocotb.test()
async def test_gap_inside_a_sum(dut):
    """en low in the middle of a sum pauses it; the sum still comes out right."""
    await setup(dut)
    random.seed(2)
    pairs = [(rand8(), rand8()) for _ in range(12)]
    for i, (a, b) in enumerate(pairs):
        await step(dut, a=a, b=b, first=int(i == 0))
        if i % 4 == 3:
            await step(dut, a=rand8(), b=rand8(), first=1, en=0)
    await step(dut, a=0, b=0, first=1)
    want = sum(a * b for a, b in pairs)
    assert get(dut, "result") == want, f"result should be {want}, got {get(dut, 'result')}"


@cocotb.test()
async def test_pass_through_one_tick_late(dut):
    """a_out, b_out and first_out are registered: they show the inputs from the last edge."""
    await setup(dut)
    random.seed(3)
    for _ in range(40):
        a, b, f = rand8(), rand8(), random.randint(0, 1)
        await step(dut, a=a, b=b, first=f)
        assert (get(dut, "a_out"), get(dut, "b_out"), get(dut, "first_out")) == (a, b, f)
        # change the inputs mid-cycle: the outputs must NOT follow until the next edge
        await FallingEdge(dut.clk)
        dut.a_in.value = rand8()
        dut.b_in.value = rand8()
        dut.first_in.value = 1 - f
        await ReadOnly()
        assert get(dut, "first_out") == f, (
            "first_out changed between clock edges: it should be a register "
            "(set inside the always @(posedge clk) block), not a wire"
        )
        assert (get(dut, "a_out"), get(dut, "b_out")) == (a, b)


@cocotb.test()
async def test_extremes(dut):
    """-128 * -128 summed 1000 times = 16,384,000 (needs the full 32 bits)."""
    await setup(dut)
    for k in range(1000):
        await step(dut, a=-128, b=-128, first=int(k == 0))
    await step(dut, a=0, b=0, first=1)
    assert get(dut, "result") == 16_384_000, f"got {get(dut, 'result')}"


@cocotb.test()
async def test_reset_mid_sum(dut):
    """rst in the middle clears acc AND result."""
    await setup(dut)
    await step(dut, a=9, b=9, first=1)
    await step(dut, a=1, b=1, first=1)
    await step(dut, rst=1)
    for p in PORTS:
        assert get(dut, p) == 0, f"{p} should be 0 after rst, got {get(dut, p)}"
