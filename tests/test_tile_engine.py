"""Tests for tile_engine: on-chip A/B buffers + a back-to-back pass controller + matmul_unit.

How every test talks to the chip:
    1. load_b writes a B tile (row k of B into b_buf[base + k]) while the engine is idle.
       b_buf is big enough for every weight of the net, so B tiles are loaded once and
       each pass says where its tile starts (b_base).
    2. load_a writes an A tile into one of the two A banks (column k into bank b, entry k).
    3. start_pass pulses start with K, shift and the A bank. While a pass is feeding, the
       next start waits in the pending slot (ready = 0) and begins with no gap.
    4. A monitor records every done pulse (the cycle, acc_all and q_all at that moment).
       Passes come out in the order they were started, and each must equal
       acc = A @ B and q = relu_quant(acc, shift) = min(max(acc, 0) >> shift, 127).

Timing the tests check (KMIN = 2N - 1, K_eff = max(K, KMIN)):
    - from idle: done comes exactly K_eff + 3N cycles after the edge that saw start
      (1 cycle of buffer read register, K_eff feed, 2N - 1 until every PE is done,
      then N cycles for the N shared relu_quants to do one row each)
    - back to back: each done comes exactly K_eff (of that pass) cycles after the last one,
      so the array never waits between passes

The driver (run_stream) keeps the array busy like a real one would: as soon as pass p-1
begins feeding from one A bank, it pulses start for pass p (which waits in the pending
slot) on the same cycle as writing p's column 0 into the other bank, then one column per
cycle. The engine never reads a column before the cycle it is written, so this is safe.

Inputs are set just after a falling edge and outputs are read just after the
next rising edge (ReadOnly).
"""

import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

# ---------------------------------------------------------------- helpers


def get_n(dut):
    return int(dut.N.value)


def get_kw(dut):
    return int(dut.KW.value)


def get_aw(dut):
    return int(dut.AW.value)


def latency(dut, K):
    """Cycles from the start edge to done, for a pass that starts while idle."""
    return k_eff(dut, K) + 3 * get_n(dut)


def k_eff(dut, K):
    return max(K, 2 * get_n(dut) - 1)


def pack(values, width=8):
    mask = (1 << width) - 1
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & mask) << (k * width)
    return out


def unpack(dut, name, n, width):
    bits = getattr(dut, name).value
    assert bits.is_resolvable, (
        f"{name} has x or z bits: is it connected all the way? Also check that a_col / b_row "
        "are 0 outside real columns (a buffer entry that was never written reads as x)."
    )
    raw = bits.to_unsigned()
    mask, top = (1 << width) - 1, 1 << (width - 1)
    m = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            w = (raw >> ((i * n + j) * width)) & mask
            m[i, j] = w - (1 << width) if w & top else w
    return m


def relu_quant(x, shift):
    return np.minimum(np.maximum(x, 0) >> shift, 127)


def rand_tile(rng, rows, cols, lo=-128, hi=127):
    return rng.integers(lo, hi + 1, size=(rows, cols), dtype=np.int64)


def bit(sig):
    v = sig.value
    assert v.is_resolvable, f"{sig._name} has x or z bits: is it connected?"
    return int(v)


class Engine:
    """Clock, reset, and a monitor that counts cycles, sees passes begin, records dones."""

    def __init__(self, dut):
        self.dut = dut
        self.n = get_n(dut)
        self.cycle = 0       # rising edges since reset ended
        self.dones = []      # (cycle, acc, q) for every done pulse
        self.starts = []     # the edge that saw each start
        self.begins = []     # the edge each pass began feeding

    async def begin(self):
        dut = self.dut
        cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
        await FallingEdge(dut.clk)
        dut.rst.value = 1
        for name in ("start", "k_len", "shift", "a_bank", "b_base", "a_we", "b_we",
                     "a_addr", "b_addr", "a_data", "b_data"):
            getattr(dut, name).value = 0
        for _ in range(2):
            await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.rst.value = 0
        cocotb.start_soon(self._monitor())

    async def _monitor(self):
        dut = self.dut
        ready_before = 1
        while True:
            await RisingEdge(dut.clk)
            await ReadOnly()
            self.cycle += 1
            ready = bit(dut.ready)
            if ready and not ready_before:
                self.begins.append(self.cycle)  # the pending pass just began
            ready_before = ready
            if bit(dut.done):
                self.dones.append((self.cycle, unpack(dut, "acc_all", self.n, get_aw(dut)),
                                   unpack(dut, "q_all", self.n, 8)))

    async def wait_cycles(self, c):
        for _ in range(c):
            await FallingEdge(self.dut.clk)

    async def wait_until(self, cond, what, limit=5000):
        for _ in range(limit):
            if cond():
                return
            await FallingEdge(self.dut.clk)
        raise AssertionError(f"waited {limit} cycles for {what}")

    async def wait_idle(self):
        await FallingEdge(self.dut.clk)
        await self.wait_until(lambda: bit(self.dut.busy) == 0, "busy = 0")


async def load_a(dut, A, bank):
    """A is (N x K). Writes column k of A into bank `bank`, entry k, one per clock."""
    kw = get_kw(dut)
    for k in range(A.shape[1]):
        await FallingEdge(dut.clk)
        dut.a_we.value = 1
        dut.a_addr.value = (bank << kw) | k
        dut.a_data.value = pack(A[:, k])
    await FallingEdge(dut.clk)
    dut.a_we.value = 0


async def load_b(dut, B, base=0):
    """B is (K x N). Writes row k of B into b_buf[base + k], one per clock."""
    for k in range(B.shape[0]):
        await FallingEdge(dut.clk)
        dut.b_we.value = 1
        dut.b_addr.value = base + k
        dut.b_data.value = pack(B[k, :])
    await FallingEdge(dut.clk)
    dut.b_we.value = 0


async def start_pass(eng, K, shift, bank, base=0):
    """Wait until ready = 1, then pulse start for one cycle (call right after a falling edge)."""
    dut = eng.dut
    await eng.wait_until(lambda: bit(dut.ready) == 1, "ready = 1")
    dut.start.value = 1
    dut.k_len.value = K
    dut.shift.value = shift
    dut.a_bank.value = bank
    dut.b_base.value = base
    await RisingEdge(dut.clk)
    await ReadOnly()
    edge = eng.cycle + 1  # the monitor counts this same edge
    eng.starts.append(edge)
    assert bit(dut.busy) == 1, "busy should be 1 right after start"
    if bit(dut.ready) == 1:
        eng.begins.append(edge)  # nothing was feeding, so it began at once
    await FallingEdge(dut.clk)
    dut.start.value = 0


async def start_and_load(eng, A, bank, shift, base=0):
    """Pulse start on the same cycle as writing column 0 of A, then one column per cycle.

    The engine reads column k no earlier than the cycle it is written, so this is safe even
    if the pass begins at once. a_we is left on (it keeps rewriting the last column with the
    same value, which changes nothing) so the next pass can follow without a lost cycle."""
    dut = eng.dut
    kw = get_kw(dut)
    for k in range(A.shape[1]):
        await FallingEdge(dut.clk)
        if k == 0:
            assert bit(dut.ready) == 1, "start while the pending slot is full"
            dut.start.value = 1
            dut.k_len.value = A.shape[1]
            dut.shift.value = shift
            dut.a_bank.value = bank
            dut.b_base.value = base
            began_before = len(eng.begins)
        elif k == 1:
            dut.start.value = 0
        dut.a_we.value = 1
        dut.a_addr.value = (bank << kw) | k
        dut.a_data.value = pack(A[:, k])
        if k == 0:
            await RisingEdge(dut.clk)
            await ReadOnly()
            edge = eng.cycle + 1  # the monitor counts this same edge
            eng.starts.append(edge)
            if bit(dut.ready) == 1 and len(eng.begins) == began_before:
                eng.begins.append(edge)  # nothing was feeding, so it began at once
    if A.shape[1] == 1:
        await FallingEdge(dut.clk)
        dut.start.value = 0


async def run_stream(eng, A_tiles, B, shifts, gaps=None, regions=None):
    """Run len(A_tiles) passes, ping-ponging the A banks.

    B: one matrix, loaded at base 0 here (pass p uses B[:K_p]). Or B = None and
    regions[p] = (base, B_p): tiles already sitting in b_buf, pass p uses B_p at base.
    Pass p is started (with its A streaming in) as soon as pass p-1 has begun feeding,
    because from then on bank p % 2 is free. gaps[p] = extra cycles to wait before
    pass p (a late driver). Checks every result."""
    dut = eng.dut
    await eng.wait_idle()
    first_done = len(eng.dones)
    begun = len(eng.begins)
    if regions is None:
        await load_b(dut, B)
        regions = [(0, B)] * len(A_tiles)
    for p, A in enumerate(A_tiles):
        if gaps and gaps[p]:
            await eng.wait_cycles(gaps[p])
        await eng.wait_until(lambda: len(eng.begins) >= begun + p, f"pass {p - 1} to begin")
        await start_and_load(eng, A, p % 2, shifts[p], base=regions[p][0])
    await FallingEdge(dut.clk)
    dut.a_we.value = 0
    await eng.wait_until(lambda: len(eng.dones) >= first_done + len(A_tiles), "all done pulses")
    got = eng.dones[first_done:]
    for p, (A, (_, acc, q)) in enumerate(zip(A_tiles, got)):
        K = A.shape[1]
        want = A @ regions[p][1][:K]
        assert np.array_equal(acc, want), (
            f"pass {p} (K = {K}, bank {p % 2}, b_base {regions[p][0]}): acc_all wrong\nexpected:\n{want}\ngot:\n{acc}"
        )
        wq = relu_quant(want, shifts[p])
        assert np.array_equal(q, wq), f"pass {p}: q_all wrong for shift {shifts[p]}\nexpected:\n{wq}\ngot:\n{q}"
    return got


async def stream(eng, A_tiles, B, shifts, gaps=None, regions=None):
    return await run_stream(eng, A_tiles, B, shifts, gaps, regions)


def check_spacing(eng, got, A_tiles, what):
    """Back to back: done p comes exactly K_eff(p) cycles after done p-1."""
    for p in range(1, len(got)):
        K = A_tiles[p].shape[1]
        gap = got[p][0] - got[p - 1][0]
        assert gap == k_eff(eng.dut, K), (
            f"{what}: pass {p} (K = {K}) finished {gap} cycles after pass {p - 1}, "
            f"expected exactly {k_eff(eng.dut, K)} (no gap between passes)"
        )


async def one_pass(eng, A, B, shift, bank=0, base=0):
    """Load B and A, start, check the result and that done came exactly on time."""
    dut, n = eng.dut, eng.n
    await eng.wait_idle()
    before = len(eng.dones)
    await load_b(dut, B, base)
    await load_a(dut, A, bank)
    await start_pass(eng, A.shape[1], shift, bank, base)
    await eng.wait_until(lambda: len(eng.dones) > before, "done")
    cyc, acc, q = eng.dones[before]
    K = A.shape[1]
    took = cyc - eng.starts[-1]
    assert took == latency(dut, K), (
        f"K = {K}: done came {took} cycles after start, "
        f"expected K_eff + 3N = {k_eff(dut, K)} + {3 * n} = {latency(dut, K)}"
    )
    want = A @ B
    assert np.array_equal(acc, want), f"K = {K}: acc_all wrong\nexpected:\n{want}\ngot:\n{acc}"
    assert np.array_equal(q, relu_quant(want, shift)), f"K = {K}: q_all wrong"
    await eng.wait_cycles(2)
    assert bit(dut.done) == 0, "done should be a 1-cycle pulse"


# ---------------------------------------------------------------- single passes


@cocotb.test()
async def test_identity(dut):
    """A @ I = A, one pass. Small numbers, easy to follow in the waveform."""
    eng = Engine(dut)
    await eng.begin()
    n = eng.n
    A = np.arange(1, n * n + 1).reshape(n, n)
    await one_pass(eng, A, np.eye(n, dtype=np.int64), shift=0)


@cocotb.test()
async def test_single_pass_lengths(dut):
    """One pass at a time for K = 1, 2, 6, 7, 14, 15, 16, 40, 80 (K < 2N - 1 is padded with zeros)."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(1)
    for K in (1, 2, 6, 7, 14, 15, 16, 40, 80):
        await one_pass(eng, rand_tile(rng, eng.n, K), rand_tile(rng, K, eng.n), shift=8)


@cocotb.test()
async def test_rerun_after_idle(dut):
    """More passes after the engine went idle: no leftovers from the one before."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(2)
    n = eng.n
    await one_pass(eng, rand_tile(rng, n, 9), rand_tile(rng, 9, n), shift=3)
    await eng.wait_cycles(20)
    await one_pass(eng, rand_tile(rng, n, 9), rand_tile(rng, 9, n), shift=3)
    await one_pass(eng, rand_tile(rng, n, 9), rand_tile(rng, 9, n), shift=3, bank=1)


@cocotb.test()
async def test_relu_quant_shifts(dut):
    """q_all for shifts 0, 5, 8, 12, 31."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(3)
    n = eng.n
    for s in (0, 5, 8, 12, 31):
        await one_pass(eng, rand_tile(rng, n, 15), rand_tile(rng, 15, n), shift=s)


# ---------------------------------------------------------------- back to back


@cocotb.test()
async def test_back_to_back(dut):
    """10 passes of K = 15 with one B and ping-pong A: done every K_eff cycles exactly."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(4)
    n, K = eng.n, 15
    B = rand_tile(rng, K, n)
    A_tiles = [rand_tile(rng, n, K) for _ in range(10)]
    got = await stream(eng, A_tiles, B, [8] * 10)
    check_spacing(eng, got, A_tiles, "K = 15 stream")
    total = got[-1][0] - eng.starts[-10]
    want = 9 * k_eff(dut, K) + latency(dut, K)
    assert total == want, (
        f"10 passes took {total} cycles from the first start, expected 9 * K_eff + latency = {want}"
    )


@cocotb.test()
async def test_gesture_lengths_back_to_back(dut):
    """Streams like the gesture layers: conv1 K=15, conv2 K=40, fc K=80."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(5)
    n = eng.n
    for K, count in ((15, 12), (40, 5), (80, 2)):
        B = rand_tile(rng, K, n)
        A_tiles = [rand_tile(rng, n, K) for _ in range(count)]
        got = await stream(eng, A_tiles, B, [8] * count)
        check_spacing(eng, got, A_tiles, f"K = {K} stream")


@cocotb.test()
async def test_mixed_k_back_to_back(dut):
    """Different K in one stream (pass p uses the first K rows of B), short K padded."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(6)
    n = eng.n
    Ks = [15, 3, 40, 1, 7, 80, 2, 8]
    B = rand_tile(rng, max(Ks), n)
    A_tiles = [rand_tile(rng, n, K) for K in Ks]
    got = await stream(eng, A_tiles, B, [5] * len(Ks))
    check_spacing(eng, got, A_tiles, "mixed K stream")


@cocotb.test()
async def test_shift_per_pass(dut):
    """Each pass keeps its own shift, even while the next pass (other shift) is feeding."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(7)
    n, K = eng.n, 10
    B = rand_tile(rng, K, n, 0, 127)
    A_tiles = [rand_tile(rng, n, K, 0, 127) for _ in range(6)]
    await stream(eng, A_tiles, B, [0, 31, 5, 12, 8, 1])


@cocotb.test()
async def test_late_driver(dut):
    """The driver is sometimes late: the engine flushes, waits, then carries on correctly."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(8)
    n, K = eng.n, 12
    B = rand_tile(rng, K, n)
    A_tiles = [rand_tile(rng, n, K) for _ in range(8)]
    await stream(eng, A_tiles, B, [6] * 8, gaps=[0, 0, 20, 0, 3, 40, 0, 11])


@cocotb.test()
async def test_weights_stay(dut):
    """Three B tiles loaded once at different bases, then many streams that switch
    between them (even inside one stream) without ever reloading B."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(9)
    n = eng.n
    tiles = [(0, rand_tile(rng, 15, n)), (15, rand_tile(rng, 40, n)), (55, rand_tile(rng, 80, n))]
    for base, B in tiles:
        await load_b(dut, B, base)
    for _ in range(2):
        order = [0, 0, 1, 2, 1, 0, 2]
        regions = [tiles[t] for t in order]
        A_tiles = [rand_tile(rng, n, tiles[t][1].shape[0]) for t in order]
        got = await stream(eng, A_tiles, None, [8] * len(order), regions=regions)
        check_spacing(eng, got, A_tiles, "stream switching b_base")


@cocotb.test()
async def test_biggest_sum_fits(dut):
    """K = 255 (the largest), all -128: 255 * 16384 = 4,177,920 must fit in AW bits."""
    eng = Engine(dut)
    await eng.begin()
    n = eng.n
    A = np.full((n, 255), -128)
    await one_pass(eng, A, np.full((255, n), -128), shift=15)
    await one_pass(eng, A, np.full((255, n), 127), shift=0)


@cocotb.test()
async def test_banks_separate(dut):
    """Writing bank 1 does not touch bank 0 (and the other way round)."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(10)
    n, K = eng.n, 9
    B = rand_tile(rng, K, n)
    A0, A1 = rand_tile(rng, n, K), rand_tile(rng, n, K)
    await load_b(dut, B)
    await load_a(dut, A0, 0)
    await load_a(dut, A1, 1)
    for bank, A in ((1, A1), (0, A0), (1, A1)):
        before = len(eng.dones)
        await start_pass(eng, K, 0, bank)
        await eng.wait_until(lambda: len(eng.dones) > before, "done")
        assert np.array_equal(eng.dones[before][1], A @ B), f"bank {bank} gave the wrong A"
        await eng.wait_idle()


@cocotb.test()
async def test_ready_and_busy(dut):
    """ready drops while a pass waits in the pending slot; busy stays 1 until captured."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(11)
    n, K = eng.n, 15
    await load_b(dut, rand_tile(rng, K, n))
    await load_a(dut, rand_tile(rng, n, K), 0)
    assert bit(dut.ready) == 1 and bit(dut.busy) == 0, "idle: ready 1, busy 0"
    await start_pass(eng, K, 0, 0)
    assert bit(dut.ready) == 1, "the first pass begins at once, so the slot stays empty"
    await start_pass(eng, K, 0, 1)
    assert bit(dut.ready) == 0, "a second start while the first is feeding fills the slot"
    await load_a(dut, rand_tile(rng, n, K), 1)
    await eng.wait_until(lambda: len(eng.dones) >= 2, "2 done pulses")
    await eng.wait_cycles(2)
    assert bit(dut.busy) == 0, "busy should drop once the last pass is captured"


@cocotb.test()
async def test_random(dut):
    """Groups of passes with random K (1..30), shifts, values and driver gaps."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(12)
    pyrng = random.Random(12)
    n = eng.n
    for _ in range(6):
        count = pyrng.randint(1, 8)
        Ks = [pyrng.randint(1, 30) for _ in range(count)]
        B = rand_tile(rng, max(Ks), n)
        A_tiles = [rand_tile(rng, n, K) for K in Ks]
        shifts = [pyrng.randint(0, 15) for _ in range(count)]
        gaps = [pyrng.choice([0, 0, 0, 2, 9]) for _ in range(count)]
        await stream(eng, A_tiles, B, shifts, gaps=gaps)


@cocotb.test()
async def test_reset_mid_stream(dut):
    """rst in the middle of a stream: busy, done and the pending slot all clear."""
    eng = Engine(dut)
    await eng.begin()
    rng = np.random.default_rng(13)
    n, K = eng.n, 15
    await load_b(dut, rand_tile(rng, K, n))
    await load_a(dut, rand_tile(rng, n, K), 0)
    await start_pass(eng, K, 0, 0)
    await start_pass(eng, K, 0, 1)
    await eng.wait_cycles(5)
    dut.rst.value = 1
    await eng.wait_cycles(2)
    dut.rst.value = 0
    await ReadOnly()
    assert (bit(dut.busy), bit(dut.done), bit(dut.ready)) == (0, 0, 1), "rst should empty everything"
