"""Quantize the gesture CNN to int8 and build the integer-only golden model.

Run from this folder (after python gesture_train.py):
    python gesture_quantize.py

The chip only does int8 x int8 -> 32-bit sums, relu_quant (ReLU, >> shift, clip to 127)
and nothing else. golden_forward() below must use only those operations (plus max-pool),
so that in M3 the chip can be compared with it number for number.

Pipeline for one gesture x (3 channels x 52 steps), all integers:
    x_q   = quantize_inputs(x)                          int8, (3, 52)
    h1    = maxpool(relu_quant(conv(x_q, W1q), shift1))  0..127, (8, 24)
    h2    = maxpool(relu_quant(conv(h1,  W2q), shift2))  0..127, (8, 10)
    score = Wfq @ h2 flattened                           raw sums, (8,)  -> argmax

With the current weights: shift1 8, shift2 7, float 94.58% -> int8 94.64%.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gesture_data import load

HERE = Path(__file__).parent
S_IN = 16  # input scale: biggest |x| is about 4.2, so 4.2 * 16 = 67 (24..30 give the same accuracy)

# ---------------------------------------------------------------- quantization + golden model


def quantize_weights(W):
    scale = 127 / np.max(abs(W))

    return np.clip(np.round(W * scale), -127, 127).astype(np.int64)


def quantize_inputs(X, s=S_IN):
    return np.clip(np.round(X * s), -127, 127).astype(np.int64)


def im2col(x, k=5, stride=1):
    C, L = x.shape

    P = (L - k) // stride + 1  # gives us how many windows
    rows = []

    for p in range(P):
        row = x[
            :, p * stride : p * stride + k
        ]  # all channels, k steps starting at this window
        rows.append(row.reshape(-1))
    A = np.array(rows)
    return A


def conv_acc(x, Wq):
    A = im2col(x)
    B = Wq
    F, C, k = Wq.shape

    Br = B.reshape(F, C * k).T

    acc = (A @ Br).T

    return acc


def relu_quant(acc, shift):
    return np.minimum(np.maximum(acc, 0) >> shift, 127)


def maxpool(h):
    P = h.shape[1]
    even = P // 2 * 2
    h = h[:, :even]
    F, p = h.shape
    H = h.reshape(F, p // 2, 2)

    return H.max(axis=2)


def golden_forward(x_q, W1q, W2q, Wfq, shift1, shift2):
    h1 = maxpool(relu_quant(conv_acc(x_q, W1q), shift1))
    h2 = maxpool(relu_quant(conv_acc(h1, W2q), shift2))
    scores = Wfq @ h2.reshape(-1)

    return scores


def pick_shift(accs):
    biggest = np.maximum(accs, 0).max()
    for i in range(32):
        shifted = biggest >> i

        if shifted <= 127:
            return i


# ---------------------------------------------------------------- checks + main


def check_conv():
    """Your im2col conv must give exactly what PyTorch's conv1d gives, on random ints."""
    rng = np.random.default_rng(0)
    for C, L in ((3, 52), (8, 24)):
        x = rng.integers(-127, 128, (C, L))
        W = rng.integers(-127, 128, (8, C, 5))
        ref = F.conv1d(
            torch.tensor(x[None]).double(), torch.tensor(W).double(), stride=1
        )[0]
        mine = conv_acc(x, W)
        assert mine is not None, "conv_acc returned nothing"
        assert (
            mine.shape == ref.shape
        ), f"conv_acc shape {mine.shape}, expected {tuple(ref.shape)}"
        assert np.array_equal(
            mine, ref.numpy().astype(np.int64)
        ), f"conv_acc values wrong for C={C}"
    print("check_conv: im2col conv matches torch conv1d")


def float_forward(X, W1, W2, Wf):
    """The trained float model, for comparison (same math as gesture_train.py in eval mode)."""
    t = torch.tensor(X)
    h = F.max_pool1d(F.relu(F.conv1d(t, torch.tensor(W1), stride=1)), 2)
    h = F.max_pool1d(F.relu(F.conv1d(h, torch.tensor(W2), stride=1)), 2)
    return (h.flatten(1) @ torch.tensor(Wf).T).numpy()


if __name__ == "__main__":
    d = load()
    w = np.load(HERE / "gesture_weights_float.npz")
    W1, W2, Wf = w["conv1"], w["conv2"], w["fc"]
    check_conv()

    W1q, W2q, Wfq = quantize_weights(W1), quantize_weights(W2), quantize_weights(Wf)
    Xq_train, Xq_test = quantize_inputs(d["X_train"]), quantize_inputs(d["X_test"])

    shift1 = pick_shift([conv_acc(x, W1q) for x in Xq_train])
    h1_train = [maxpool(relu_quant(conv_acc(x, W1q), shift1)) for x in Xq_train]
    shift2 = pick_shift([conv_acc(h, W2q) for h in h1_train])
    print(f"shift1 {shift1}, shift2 {shift2}")

    float_acc = 100 * np.mean(
        float_forward(d["X_test"], W1, W2, Wf).argmax(1) == d["y_test"]
    )
    scores = np.array(
        [golden_forward(x, W1q, W2q, Wfq, shift1, shift2) for x in Xq_test]
    )
    int8_acc = 100 * np.mean(scores.argmax(1) == d["y_test"])
    print(
        f"float {float_acc:.2f}%   int8 {int8_acc:.2f}%   max |score| {np.abs(scores).max()}"
    )

    np.savez(
        HERE / "gesture_weights_int8.npz",
        W1q=W1q.astype(np.int8),
        W2q=W2q.astype(np.int8),
        Wfq=Wfq.astype(np.int8),
        s_in=S_IN,
        shift1=shift1,
        shift2=shift2,
    )
    print("saved gesture_weights_int8.npz")
