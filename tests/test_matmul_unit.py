"""Tests for matmul_unit (skews + systolic array), compared against numpy.

Unlike the systolic_array tests, Python does no skewing here:
on tick t it sends column t of A and row t of B, plain, and the hardware
makes the staircase itself.
"""
import random

import numpy as np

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


def read_acc(dut):
    n = get_n(dut)
    bits = dut.acc_all.value
    assert bits.is_resolvable, (
        "acc_all has x or z bits, so something isn't driven.\n"
        "z = a wire connected to nothing (an instance output not hooked up?)\n"
        "x = unknown (a wire driven twice?)\n"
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
    dut.a_col.value = 0
    dut.b_row.value = 0
    dut.first.value = 0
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


async def run_matmul(dut, A, B, pause_at=None):
    """Clear, send plain column t of A and row t of B each tick, then zeros to drain."""
    n = get_n(dut)
    k_len = A.shape[1]
    await step(dut, clear=1)
    for t in range(k_len + 2 * (n - 1)):
        a_vec = A[:, t] if t < k_len else None      # column t of A: NO skewing in Python
        b_vec = B[t, :] if t < k_len else None      # row t of B
        await step(dut, a_vec, b_vec)
        if t == pause_at:
            for _ in range(3):
                await step(dut, [99] * n, [-99] * n, en=0)
    return read_acc(dut)


def check(got, want, what):
    assert np.array_equal(got, want), f"{what}\nexpected C:\n{want}\ngot C:\n{got}\nwrong spots (True = wrong):\n{got != want}"


# ---------------- tests ----------------

@cocotb.test()
async def test_reset(dut):
    await setup(dut)
    await ReadOnly()
    check(read_acc(dut), np.zeros((get_n(dut),) * 2, dtype=np.int64), "after reset")


@cocotb.test()
async def test_identity(dut):
    """A x I == A."""
    await setup(dut)
    n = get_n(dut)
    A = np.arange(1, n * n + 1, dtype=np.int64).reshape(n, n)
    check(await run_matmul(dut, A, np.eye(n, dtype=np.int64)), A, "A x identity should equal A")


@cocotb.test()
async def test_small_example(dut):
    """The worked 2x2 example (top-left corner), padded out to N x N with zeros."""
    await setup(dut)
    n = get_n(dut)
    A = np.zeros((n, n), dtype=np.int64)
    B = np.zeros((n, n), dtype=np.int64)
    A[:2, :2] = [[1, 2], [3, 4]]
    B[:2, :2] = [[5, 6], [7, 8]]
    got = await run_matmul(dut, A, B)
    check(got, A @ B, "the 2x2 example: top-left should be [[19, 22], [43, 50]]")


@cocotb.test()
async def test_square_random(dut):
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(11)
    for trial in range(5):
        A = rng.integers(-128, 128, (n, n), dtype=np.int64)
        B = rng.integers(-128, 128, (n, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"trial {trial}")


@cocotb.test()
async def test_long_k(dut):
    """K = 1, 7, 64 (64 is the first layer of the digit net)."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(12)
    for k_len in [1, 7, 64]:
        A = rng.integers(-128, 128, (n, k_len), dtype=np.int64)
        B = rng.integers(-128, 128, (k_len, n), dtype=np.int64)
        check(await run_matmul(dut, A, B), A @ B, f"K = {k_len}")


@cocotb.test()
async def test_back_to_back(dut):
    """Two matmuls in a row: nothing from the first may leak into the second."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(13)
    A1, B1, A2, B2 = (rng.integers(-128, 128, (n, n), dtype=np.int64) for _ in range(4))
    check(await run_matmul(dut, A1, B1), A1 @ B1, "first matmul")
    check(await run_matmul(dut, A2, B2), A2 @ B2, "second matmul (leftovers from the first?)")


@cocotb.test()
async def test_extremes(dut):
    await setup(dut)
    n = get_n(dut)
    A = np.full((n, 64), -128, dtype=np.int64)
    B = np.full((64, n), -128, dtype=np.int64)
    check(await run_matmul(dut, A, B), A @ B, "all -128, K = 64")


@cocotb.test()
async def test_enable_pause(dut):
    """Pausing with en=0 must freeze the skews AND the array together."""
    await setup(dut)
    n = get_n(dut)
    rng = np.random.default_rng(14)
    A = rng.integers(-128, 128, (n, 8), dtype=np.int64)
    B = rng.integers(-128, 128, (8, n), dtype=np.int64)
    check(await run_matmul(dut, A, B, pause_at=3), A @ B, "paused 3 ticks at t=3 (is en wired to the skews too?)")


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
    """Feed the passes back to back, NOT skewed (matmul_unit skews a, b and first itself),
    and check acc_all and result_all after every tick."""
    n = get_n(dut)
    rng = random.Random(seed)
    A_cols, B_rows, firsts, accs, results = make_stream(passes, n)
    G = len(firsts)
    t = 0
    while t < G + 3 * (n - 1) + 2:
        await FallingEdge(dut.clk)
        if bubbles and rng.random() < bubbles:
            before = (read_grid(dut, "acc_all"), read_grid(dut, "result_all"))
            dut.en.value = 0
            dut.first.value = rng.getrandbits(1)
            dut.a_col.value = rng.getrandbits(8 * n)
            dut.b_row.value = rng.getrandbits(8 * n)
            await RisingEdge(dut.clk)
            await ReadOnly()
            assert np.array_equal(read_grid(dut, "acc_all"), before[0]), "en=0 changed acc_all"
            assert np.array_equal(read_grid(dut, "result_all"), before[1]), "en=0 changed result_all"
            continue
        dut.en.value = 1
        dut.a_col.value = pack(A_cols[t] if t < G else [0] * n)
        dut.b_row.value = pack(B_rows[t] if t < G else [0] * n)
        dut.first.value = firsts[t] if t < G else 0
        await RisingEdge(dut.clk)
        await ReadOnly()

        want_acc = np.zeros((n, n), dtype=np.int64)
        want_res = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            for j in range(n):
                g = min(t - i - j, G - 1)
                if g >= 0:
                    want_acc[i, j] = accs[g][i, j]
                    want_res[i, j] = results[g][i, j]
        got_acc, got_res = read_grid(dut, "acc_all"), read_grid(dut, "result_all")
        assert np.array_equal(got_res, want_res), show("result_all", want_res, got_res, t)
        assert np.array_equal(got_acc, want_acc), show("acc_all", want_acc, got_acc, t)
        t += 1

    A, B = passes[-1]
    got = read_grid(dut, "result_all")
    assert np.array_equal(got, A @ B), show("final result_all", A @ B, got, t)


def rand_pass(rng, n, K, lo=-128, hi=127):
    A = np.array([[rng.randint(lo, hi) for _ in range(K)] for _ in range(n)], dtype=np.int64)
    B = np.array([[rng.randint(lo, hi) for _ in range(n)] for _ in range(K)], dtype=np.int64)
    return A, B


@cocotb.test()
async def test_first_back_to_back(dut):
    """6 passes of K=7 with first instead of clear: no gaps, every answer right."""
    await setup(dut)
    rng = random.Random(1)
    await run_stream(dut, [rand_pass(rng, get_n(dut), 7) for _ in range(6)])


@cocotb.test()
async def test_first_mixed_k(dut):
    """Passes of K = 1, 2, 15, 3, 40, 5, 80 back to back."""
    await setup(dut)
    rng = random.Random(2)
    await run_stream(dut, [rand_pass(rng, get_n(dut), K) for K in (1, 2, 15, 3, 40, 5, 80)])


@cocotb.test()
async def test_first_en_bubbles(dut):
    """en=0 on ~30% of ticks (junk inputs, junk first): everything, skews too, pauses."""
    await setup(dut)
    rng = random.Random(3)
    passes = [rand_pass(rng, get_n(dut), rng.randint(1, 12)) for _ in range(8)]
    await run_stream(dut, passes, bubbles=0.3, seed=3)


@cocotb.test()
async def test_first_random(dut):
    """20 passes, random K 1..20, random int8."""
    await setup(dut)
    rng = random.Random(4)
    await run_stream(dut, [rand_pass(rng, get_n(dut), rng.randint(1, 20)) for _ in range(20)])
