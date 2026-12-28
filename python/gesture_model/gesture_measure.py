"""M4: where do the 3058 cycles go?

Run `make gesture` in tests/ first (it saves the measured cycles per layer to
tests/sim_build/gesture_cycles.json), then here:
    python gesture_measure.py

You predict each layer's cycles with a formula, and main() checks your prediction
against what the simulation measured. If they match, you really understand where
the time goes, and then you can see which part of the chip to fix in M5.

Every layer is one matmul on the chip:  A (M x K)  @  B (K x out)
    conv1:  M = window positions, K = C*k numbers per window, out = filters
    conv2:  same idea, its input is h1
    fc:     M = 1 (one gesture), K = all of h2 flattened, out = 8 gestures
"""

import json
import math
from pathlib import Path

N = 4  # the array is N x N
CLOCK_HZ = 50e6  # Tang Nano 20K clock (27 MHz crystal, a PLL can make 50 MHz)
BAUD = 115_200  # UART speed
BITS_PER_BYTE = 10  # UART sends a start bit + 8 data bits + a stop bit

L, C_IN, K_SIZE, STRIDE, FILTERS, CLASSES = 315, 3, 5, 2, 8, 8

MEASURED = (
    Path(__file__).resolve().parent.parent.parent
    / "tests"
    / "sim_build"
    / "gesture_cycles.json"
)


# ---------------------------------------------------------------- the model


# Each layer as one matmul (name, M, K, out): M windows, K numbers per window, out filters.
def layer_shapes():
    # conv1: input x is (3, 315)
    P1 = (L - K_SIZE) // STRIDE + 1  # 156 window positions
    K1 = C_IN * K_SIZE  # 15 numbers per window
    L1 = P1 // 2  # h1 is 78 long after maxpool

    # conv2: input h1 is (8, 78)
    P2 = (L1 - K_SIZE) // STRIDE + 1  # 37 window positions
    K2 = FILTERS * K_SIZE  # 40 numbers per window
    L2 = P2 // 2  # h2 is 18 long after maxpool

    # fc: input h2 (8, 18) flattened into one row
    K3 = FILTERS * L2  # 144

    return [
        ("conv1", P1, K1, FILTERS),
        ("conv2", P2, K2, FILTERS),
        ("fc", 1, K3, CLASSES),
    ]


# 4x4 tiles needed to cover the M x out result (short groups are padded up to n).
def passes(M, out, n=N):
    return math.ceil(M / n) * math.ceil(out / n)


# Each pass: K data cycles + 2n overhead (shift setup, clear, 2(n-1) drain).
def cycles(M, K, out, n=N):
    pTime = K + 2 * n
    return passes(M, out, n) * pTime


# Useful multiplies / every MAC the n x n PEs could have done in that time.
def utilization(M, K, out, n=N):
    return (M * K * out) / (cycles(M, K, out, n) * n**2)


# Bytes the driver sends in: n of A + n of B on every data cycle.
def bytes_in(M, K, out, n=N):
    per_cycle = 2 * n  # n bytes of A + n bytes of B
    return passes(M, out, n) * K * per_cycle


# Seconds on the board: compute at CLOCK_HZ, and the gesture over UART (945 in, 1 out).
def board_times(total_cycles):
    compute = total_cycles / CLOCK_HZ
    uart_bytes = C_IN * L + 1  # the gesture in, the prediction out
    uart = uart_bytes * BITS_PER_BYTE / BAUD
    return compute, uart


# ---------------------------------------------------------------- plumbing


def main():
    measured = json.loads(MEASURED.read_text()) if MEASURED.exists() else None
    if measured is None:
        print(f"(no {MEASURED.name} yet: run `make gesture` in tests/ to measure)\n")

    print(
        f"{'layer':6} {'M':>4} {'K':>4} {'out':>4} {'passes':>7} {'cycles':>7} "
        f"{'measured':>9} {'util':>6} {'bytes in':>9}"
    )
    total = 0
    for name, M, K, out in layer_shapes():
        c = cycles(M, K, out)
        m = measured[name] if measured else None
        total += c
        print(
            f"{name:6} {M:4} {K:4} {out:4} {passes(M, out):7} {c:7} "
            f"{m if m is not None else '-':>9} {utilization(M, K, out):6.1%} "
            f"{bytes_in(M, K, out):9}"
        )
        if m is not None:
            assert (
                c == m
            ), f"{name}: your formula says {c} cycles, the sim measured {m:.0f}"

    print(f"\ntotal: {total} cycles per gesture")
    if measured:
        print("every layer matches the simulation")

    compute_s, uart_s = board_times(total)
    print(
        f"\non the board: compute {compute_s * 1e6:.0f} us, UART {uart_s * 1e3:.1f} ms "
        f"(UART is {uart_s / compute_s:.0f}x longer)"
    )


if __name__ == "__main__":
    main()
