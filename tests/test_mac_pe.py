"""Tests for mac_pe (one multiply-accumulate processing element).

mac_pe has two ways to start a new sum, and both are tested here:
  clear = 1:     acc <- 0                     (the tests up to test_extremes)
  first_in = 1:  result <- acc, acc <- a*b    (the "first flag" tests after that)
Priority on each rising edge: rst > clear > en.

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
    dut.first_in.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a=0, b=0, en=1, clear=0, rst=0, first=0):
    """Drive the inputs, let ONE rising edge happen, then wait until outputs settle."""
    await FallingEdge(dut.clk)
    dut.rst.value = rst
    dut.clear.value = clear
    dut.en.value = en
    dut.first_in.value = first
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


PORTS = ("first_out", "a_out", "b_out", "acc", "result")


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
    """After reset, acc and the pass-through outputs are all 0."""
    await setup(dut)
    await ReadOnly()   # wait until signals settle before reading them
    for p in PORTS:
        assert get(dut, p) == 0, f"{p} should be 0 after reset, got {get(dut, p)}"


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


# ---------------- the first flag ----------------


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
async def test_first_negative(dut):
    """Signed products on both sides of a first boundary."""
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
async def test_first_enable_low_holds(dut):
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
async def test_first_out_one_tick_late(dut):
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
async def test_first_extremes(dut):
    """-128 * -128 summed 1000 times with first, then saved into result: 16,384,000."""
    await setup(dut)
    for k in range(1000):
        await step(dut, a=-128, b=-128, first=int(k == 0))
    await step(dut, a=0, b=0, first=1)
    assert get(dut, "result") == 16_384_000, f"got {get(dut, 'result')}"


@cocotb.test()
async def test_first_reset_mid_sum(dut):
    """rst in the middle clears acc AND result."""
    await setup(dut)
    await step(dut, a=9, b=9, first=1)
    await step(dut, a=1, b=1, first=1)
    await step(dut, rst=1)
    for p in PORTS:
        assert get(dut, p) == 0, f"{p} should be 0 after rst, got {get(dut, p)}"


@cocotb.test()
async def test_clear_and_first_together(dut):
    """clear beats first (priority), and clear leaves result and first_out alone."""
    await setup(dut)
    await step(dut, a=5, b=5, first=1)
    await step(dut, a=2, b=2, first=1)          # result = 25, acc = 4
    await step(dut, a=9, b=9, first=0)          # first_out = 0 now
    await step(dut, a=7, b=7, first=1, clear=1)
    assert get(dut, "acc") == 0, "clear should zero acc even with first_in=1"
    assert get(dut, "result") == 25, "clear must not touch result"
    assert get(dut, "first_out") == 0, "clear holds the pass-throughs, first_out too"
    await step(dut, a=3, b=1, first=1)
    assert get(dut, "result") == 0, "after clear, the finished sum is 0"
    assert get(dut, "acc") == 3
