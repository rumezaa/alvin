"""Tests for systolic_array (N x N grid of mac_pe), compared against numpy.

The array does not skew its own inputs yet, so Python does it here:
at tick t, row i gets A[i][t - i] and column j gets B[t - j][j] (0 when out of range).
Then the a for k and the b for k meet at PE[i][j] on the same tick.
After K + 2*(N-1) ticks, PE[i][j] holds C[i][j] = sum over k of A[i][k] * B[k][j].

When a test fails it prints the expected and actual C matrices side by side.
A wrong row usually points at the a wiring, a wrong column at the b wiring.

The second half tests the first flag instead of clear: passes back to back with
no clear and no drain in between, checking acc_all and result_all after every tick.
"""
import random

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge


def get_n(dut):
    return int(dut.N.value)


def pack(values, width=8):
    """[v0, v1, ...] -> one integer with v0 in the lowest bits (two's complement)."""
    mask = (1 << width) - 1
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & mask) << (k * width)
    return out


def read_acc(dut):
    """acc_all -> N x N numpy array of signed ints."""
    n = get_n(dut)
    bits = dut.acc_all.value
    assert bits.is_resolvable, (
        "acc_all has x or z bits, so some accumulators are not driven.\n"
        "z = a wire connected to nothing (a PE's acc not hooked up to acc_all?)\n"
        "x = unknown (a wire driven twice, or a register never reset?)\n"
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
    dut.a_left.value = 0
    dut.b_top.value = 0
    dut.first_left.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a_vec=None, b_vec=None, en=1, clear=0):
    """Drive one tick: change inputs on the falling edge, PEs work on the rising edge."""
    n = get_n(dut)
    await FallingEdge(dut.clk)
    dut.clear.value = clear
    dut.en.value = en
    dut.a_left.value = pack(a_vec if a_vec is not None else [0] * n)
    dut.b_top.value = pack(b_vec if b_vec is not None else [0] * n)
    await RisingEdge(dut.clk)
    await ReadOnly()


async def run_matmul(dut, A, B):
    """Clear, feed A (N x K) and B (K x N) with skewing, return the array's C."""
    n = get_n(dut)
    k_len = A.shape[1]
    await step(dut, clear=1)
    for t in range(k_len + 2 * (n - 1)):
        a_vec = [A[i, t - i] if 0 <= t - i < k_len else 0 for i in range(n)]
        b_vec = [B[t - j, j] if 0 <= t - j < k_len else 0 for j in range(n)]
        await step(dut, a_vec, b_vec)
    return read_acc(dut)


def check(got, want, what):
    assert np.array_equal(got, want), f"{what}\nexpected C:\n{want}\ngot C:\n{got}\nwrong spots (True = wrong):\n{got != want}"


# ---------------- tests ----------------

@cocotb.test()
async def test_reset(dut):
    """After reset every accumulator is 0."""
    await setup(dut)
    await ReadOnly()
    check(read_acc(dut), np.zeros((get_n(dut),) * 2, dtype=np.int64), "after reset")


@cocotb.test()
async def test_identity(dut):
    """A x I == A. Small numbers, easy to read in a waveform."""
    await setup(dut)
    n = get_n(dut)
    A = np.arange(1, n * n + 1, dtype=np.int64).reshape(n, n)
    I = np.eye(n, dtype=np.int64)
    check(await run_matmul(dut, A, I), A, "A x identity should equal A")


@cocotb.test()
async def test_square_random(dut):
    """Random N x N times N x N, compared with numpy.matmul."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(1)
    for trial in range(5):
        A = rng.integers(-128, 128, (n, n), dtype=np.int64)
        B = rng.integers(-128, 128, (n, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"trial {trial}")


@cocotb.test()
async def test_long_k(dut):
    """K much longer than N (like a real layer: 64 inputs per dot product)."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(2)
    for k_len in [1, 7, 64]:
        A = rng.integers(-128, 128, (n, k_len), dtype=np.int64)
        B = rng.integers(-128, 128, (k_len, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"K = {k_len}")


@cocotb.test()
async def test_back_to_back(dut):
    """Two matmuls in a row: clear must wipe the first answer completely."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(3)
    A1, B1 = (rng.integers(-128, 128, (n, n), dtype=np.int64) for _ in range(2))
    A2, B2 = (rng.integers(-128, 128, (n, n), dtype=np.int64) for _ in range(2))
    check(await run_matmul(dut, A1, B1), A1 @ B1, "first matmul")
    check(await run_matmul(dut, A2, B2), A2 @ B2, "second matmul (leftovers from the first?)")


@cocotb.test()
async def test_extremes(dut):
    """All -128, K = 64: the biggest possible sum, 64 * 16384 in every PE."""
    await setup(dut)
    n = get_n(dut)
    A = np.full((n, 64), -128, dtype=np.int64)
    B = np.full((64, n), -128, dtype=np.int64)
    check(await run_matmul(dut, A, B), A @ B, "all -128")


@cocotb.test()
async def test_enable_pause(dut):
    """Pausing (en=0) in the middle of feeding must not change the answer."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(4)
    A = rng.integers(-128, 128, (n, n), dtype=np.int64)
    B = rng.integers(-128, 128, (n, n), dtype=np.int64)
    await step(dut, clear=1)
    for t in range(n + 2 * (n - 1)):
        a_vec = [A[i, t - i] if 0 <= t - i < n else 0 for i in range(n)]
        b_vec = [B[t - j, j] if 0 <= t - j < n else 0 for j in range(n)]
        await step(dut, a_vec, b_vec)
        if t == 2:
            for _ in range(3):   # pause 3 ticks, with junk on the inputs
                await step(dut, [99] * n, [-99] * n, en=0)
    check(read_acc(dut), A @ B, "paused for 3 ticks at t=2")


# ---------------- the first flag: passes back to back ----------------


def read_grid(dut, name):
    """acc_all / result_all -> N x N numpy array of signed ints."""
    n = get_n(dut)
    bits = getattr(dut, name).value
    assert bits.is_resolvable, (
        f"{name} has x or z bits, so some PEs are not driven.\n"
        "z = a wire connected to nothing (a PE output not hooked up?)\n"
        "x = unknown (first_in of some PE not connected, or a register never reset?)\n"
        f"{name} = {bits}"
    )
    raw = bits.to_unsigned()
    c = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            word = (raw >> ((i * n + j) * 32)) & 0xFFFFFFFF
            c[i, j] = word - (1 << 32) if word & 0x80000000 else word
    return c


def make_stream(passes, n):
    """Glue the passes into one stream and work out the expected acc/result per step."""
    A_cols, B_rows, firsts, accs, results = [], [], [], [], []
    prev = np.zeros((n, n), dtype=np.int64)
    for A, B in passes + [(np.zeros((n, 1), int), np.zeros((1, n), int))]:  # + flush
        running = np.zeros((n, n), dtype=np.int64)
        for k in range(A.shape[1]):
            A_cols.append(A[:, k])
            B_rows.append(B[k, :])
            firsts.append(int(k == 0))
            running = running + np.outer(A[:, k], B[k, :])
            accs.append(running.copy())
            results.append(prev.copy())
        prev = running
    return A_cols, B_rows, firsts, accs, results


def show(name, want, got, t):
    bad = [(i, j) for i in range(want.shape[0]) for j in range(want.shape[1]) if want[i, j] != got[i, j]]
    return (
        f"{name} wrong after tick {t}, at PE[i][j] {bad[:6]}{' ...' if len(bad) > 6 else ''}\n"
        f"expected:\n{want}\ngot:\n{got}"
    )


async def run_stream(dut, passes, bubbles=0.0, seed=0):
    """Feed the passes back to back (skewed), check acc_all and result_all every tick."""
    n = get_n(dut)
    rng = random.Random(seed)
    A_cols, B_rows, firsts, accs, results = make_stream(passes, n)
    G = len(firsts)
    t = 0
    while t < G + 3 * (n - 1) + 2:  # past the end, so the flush reaches PE[N-1][N-1]
        await FallingEdge(dut.clk)
        if bubbles and rng.random() < bubbles:
            # en = 0 with junk on the inputs: nothing may change
            before = (read_grid(dut, "acc_all"), read_grid(dut, "result_all"))
            dut.en.value = 0
            dut.first_left.value = rng.getrandbits(n)
            dut.a_left.value = rng.getrandbits(8 * n)
            dut.b_top.value = rng.getrandbits(8 * n)
            await RisingEdge(dut.clk)
            await ReadOnly()
            assert np.array_equal(read_grid(dut, "acc_all"), before[0]), "en=0 changed acc_all"
            assert np.array_equal(read_grid(dut, "result_all"), before[1]), "en=0 changed result_all"
            continue
        a = [A_cols[t - i][i] if 0 <= t - i < G else 0 for i in range(n)]
        f = [firsts[t - i] if 0 <= t - i < G else 0 for i in range(n)]
        b = [B_rows[t - j][j] if 0 <= t - j < G else 0 for j in range(n)]
        dut.en.value = 1
        dut.a_left.value = pack(a)
        dut.b_top.value = pack(b)
        dut.first_left.value = sum(bit << i for i, bit in enumerate(f))
        await RisingEdge(dut.clk)
        await ReadOnly()

        want_acc = np.zeros((n, n), dtype=np.int64)
        want_res = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            for j in range(n):
                g = min(t - i - j, G - 1)  # after the flush step, zeros keep acc at 0
                if g >= 0:
                    want_acc[i, j] = accs[g][i, j]
                    want_res[i, j] = results[g][i, j]
        got_acc, got_res = read_grid(dut, "acc_all"), read_grid(dut, "result_all")
        assert np.array_equal(got_res, want_res), show("result_all", want_res, got_res, t)
        assert np.array_equal(got_acc, want_acc), show("acc_all", want_acc, got_acc, t)
        t += 1

    # the stream is done: result_all must now be exactly the last pass's matmul
    A, B = passes[-1]
    last = A @ B
    got = read_grid(dut, "result_all")
    assert np.array_equal(got, last), show("final result_all", last, got, t)


def rand_pass(rng, n, K, lo=-128, hi=127):
    A = np.array([[rng.randint(lo, hi) for _ in range(K)] for _ in range(n)], dtype=np.int64)
    B = np.array([[rng.randint(lo, hi) for _ in range(n)] for _ in range(K)], dtype=np.int64)
    return A, B


# ---------------- tests ----------------


@cocotb.test()
async def test_first_reset(dut):
    """After reset every result is 0 too."""
    await setup(dut)
    await ReadOnly()
    n = get_n(dut)
    assert np.array_equal(read_grid(dut, "result_all"), np.zeros((n, n)))


@cocotb.test()
async def test_first_one_pass(dut):
    """One small pass (K=6), then the flush: result_all == A @ B."""
    await setup(dut)
    n = get_n(dut)
    A = np.arange(n * 6).reshape(n, 6) - 10
    B = np.arange(6 * n).reshape(6, n) % 7 - 3
    await run_stream(dut, [(A, B)])


@cocotb.test()
async def test_first_back_to_back(dut):
    """6 passes of K=7, no gaps: every PE switches pass exactly on its own tick."""
    await setup(dut)
    rng = random.Random(1)
    await run_stream(dut, [rand_pass(rng, get_n(dut), 7) for _ in range(6)])


@cocotb.test()
async def test_first_k_one(dut):
    """10 passes of K=1: first is 1 on every step."""
    await setup(dut)
    rng = random.Random(2)
    await run_stream(dut, [rand_pass(rng, get_n(dut), 1) for _ in range(10)])


@cocotb.test()
async def test_first_mixed_k(dut):
    """Passes of different lengths one after another: 1, 2, 15, 3, 40, 5."""
    await setup(dut)
    rng = random.Random(3)
    await run_stream(dut, [rand_pass(rng, get_n(dut), K) for K in (1, 2, 15, 3, 40, 5)])


@cocotb.test()
async def test_first_gesture_lengths(dut):
    """The gesture net's K values: conv1 15, conv2 40, fc 80 (two passes each)."""
    await setup(dut)
    rng = random.Random(4)
    await run_stream(dut, [rand_pass(rng, get_n(dut), K) for K in (15, 15, 40, 40, 80, 80)])


@cocotb.test()
async def test_first_en_bubbles(dut):
    """en drops to 0 on about 30% of ticks (with junk inputs): the grid just pauses."""
    await setup(dut)
    rng = random.Random(5)
    passes = [rand_pass(rng, get_n(dut), rng.randint(1, 12)) for _ in range(8)]
    await run_stream(dut, passes, bubbles=0.3, seed=5)


@cocotb.test()
async def test_first_extremes(dut):
    """All -128 for K=200 (each sum 200 * 16384 = 3,276,800), then -128 * 127 (negative)."""
    await setup(dut)
    n = get_n(dut)
    A = np.full((n, 200), -128)
    await run_stream(dut, [(A, np.full((200, n), -128)), (A, np.full((200, n), 127))])


@cocotb.test()
async def test_first_random(dut):
    """20 passes with random K (1..20) and random int8 values."""
    await setup(dut)
    rng = random.Random(6)
    await run_stream(dut, [rand_pass(rng, get_n(dut), rng.randint(1, 20)) for _ in range(20)])
