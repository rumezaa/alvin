"""
here we will quantize the weights so our chip can utilize them to run the inferencing
"""

import numpy as np
from sklearn.datasets import load_digits


# do this so weights scaled to chip int8 scale
def quantize_weights(W):
    """Float weights -> integers in -127..127."""
    scale = 127 / np.abs(W).max()
    return np.clip(np.round(W * scale), -127, 127).astype(np.int64)


def relu_quant(acc, shift):
    """Exactly what rtl/relu_quant.v does, for a whole array at once."""
    return np.minimum(np.maximum(acc, 0) >> shift, 127)


def golden_forward(x, W1q, W2q, shift1):
    """Integer-only forward pass, the same math as the chip.

    x:   (num_digits, 64) pixel values 0..16, as int64
    returns (h, scores, pred):
      h      (num_digits, 16)  layer 1 outputs after relu_quant, 0..127
      scores (num_digits, 10)  layer 2 raw sums (no relu on the last layer)
      pred   (num_digits,)     the predicted digit

    """
    acc1 = x @ W1q
    h = relu_quant(acc1, shift1)
    scores = h @ W2q
    pred = np.argmax(scores, axis=1)

    return (h, scores, pred)


def pick_shift(acc):
    """Smallest shift so the biggest positive sum fits in 0..127 after shifting."""
    biggest = np.maximum(acc, 0).max()

    for i in range(32):
        shifted = biggest >> i

        if shifted <= 127:
            return i


if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.int64)  # pixels 0..16, already integers

    d = np.load("python/weights_float.npz")
    W1, W2, test_idx = d["W1"], d["W2"], d["test_idx"]
    train_idx = np.setdiff1d(np.arange(len(y)), test_idx)

    W1q = quantize_weights(W1)
    W2q = quantize_weights(W2)

    shift1 = pick_shift(X[train_idx] @ W1q)
    print(f"Shift: {shift1}")
    print(f"W1q min/max: ({W1q.min()},{W1q.max()})")
    print(f"W2q min/max: ({W2q.min()},{W2q.max()})")

    float_pred = np.argmax(np.maximum(X[test_idx] @ W1, 0) @ W2, axis=1)
    _, _, int8_pred = golden_forward(X[test_idx], W1q, W2q, shift1)

    float_acc = (float_pred == y[test_idx]).mean()
    int8_acc = (int8_pred == y[test_idx]).mean()
    print(f"Float accuracy: {100 * float_acc:.2f}%")
    print(f"Int8 accuracy:  {100 * int8_acc:.2f}%")

    np.savez(
        "python/weights_int8.npz",
        W1q=W1q.astype(np.int8),
        W2q=W2q.astype(np.int8),
        shift1=shift1,
        test_idx=test_idx,
    )
