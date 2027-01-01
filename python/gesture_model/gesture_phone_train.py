"""Train the gesture CNN for the phone (acceleration + rotation = 6 channels) on simulated
gestures, then test it on your real remote-grip takes, which it never trains on.

    python gesture_phone_train.py                    simulated training data only
    python gesture_phone_train.py --real phone_train also your real training takes
                                                     (python/data/phone_train.npz), if any

Saves gesture_weights_phone_float.npz and gesture_weights_phone_int8.npz (W1q, W2q, Wfq,
s_in, shift1, shift2), ready for net_engine with C_IN = 6.

Preprocessing, the same for simulated and real takes (prepare() below):
  1. subtract each channel's mean: removes gravity (accelerometer) and drift (gyroscope)
  2. divide each SENSOR by one shared scale (its RMS over the 3 axes), not each axis by
     its own: that keeps which axis moved the most, which is exactly what tells
     line_right (big turn about z) from line_up (big turn about x)
  3. average blocks of 6 samples: 312 -> 52 steps
  4. for the chip: multiply by s_in and round to int8
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from gesture_data import GESTURES
from gesture_quantize import conv_acc, golden_forward, maxpool, pick_shift, quantize_weights, relu_quant
from gesture_sim import simulate

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DOWN = 6


def prepare(X):
    """(N, C, 312) recorder units -> (N, C, 52) floats, C = 3 (acceleration) or 6 (+ rotation)."""
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=2, keepdims=True)
    for s in range(0, X.shape[1], 3):  # each sensor: 3 axes share one scale
        rms = np.sqrt((X[:, s : s + 3] ** 2).mean(axis=(1, 2), keepdims=True))
        X[:, s : s + 3] /= rms + 1e-9
    N, C, L = X.shape
    return X.reshape(N, C, L // DOWN, DOWN).mean(axis=3).astype(np.float32)


def to_int8(X, s_in):
    return np.clip(np.round(X * s_in), -127, 127).astype(np.int64)


def make_model(channels):
    return nn.Sequential(
        nn.Conv1d(channels, 8, kernel_size=5, bias=False),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(8, 8, kernel_size=5, bias=False),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(80, 8, bias=False),
    )


def train(model, X, y, epochs=40, seed=0):
    torch.manual_seed(seed)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(perm), 128):
            idx = perm[i : i + 128]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:2d}: loss {total / len(Xt):.3f}")
    model.eval()
    return model


def report(name, pred, y):
    right = (pred == y).sum()
    print(f"{name}: {right}/{len(y)} = {100 * right / len(y):.1f}%")
    for g in range(8):
        got = pred[y == g]
        if len(got):
            wrong = [GESTURES[p] for p in got if p != g]
            print(f"  {GESTURES[g]:10} {(got == g).sum()}/{len(got)}" + (f"   (as {', '.join(wrong)})" if wrong else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, default=1500, help="simulated takes per gesture")
    ap.add_argument("--real", default=None, help="file in python/data with real training takes")
    ap.add_argument("--test", default="phone_remote", help="file in python/data with real test takes")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    print(f"simulating {args.sim} takes per gesture...")
    Xs, ys = simulate(args.sim, seed=0)
    X_train, y_train = prepare(Xs), ys
    if args.real:
        r = np.load(DATA / f"{args.real}.npz")
        Xr = prepare(r["X"])
        reps = max(1, len(X_train) // (4 * len(Xr)))  # real takes count for about 1/5 of the data
        X_train = np.concatenate([X_train] + [Xr] * reps)
        y_train = np.concatenate([y_train] + [r["y"]] * reps)
        print(f"plus {len(Xr)} real takes from {args.real}.npz (each used {reps}x)")

    t = np.load(DATA / f"{args.test}.npz")
    X_test, y_test = prepare(t["X"]), t["y"]
    channels = X_train.shape[1]

    print(f"training on {len(y_train)} takes, {channels} channels")
    model = train(make_model(channels), X_train, y_train, args.epochs)
    with torch.no_grad():
        pred_sim = model(torch.tensor(X_train[: len(ys)])).argmax(1).numpy()
        pred = model(torch.tensor(X_test)).argmax(1).numpy()
    print(f"\nsimulated (training) takes: {100 * (pred_sim == ys).mean():.1f}%")
    report(f"YOUR REAL takes ({args.test}, never trained on), float", pred, y_test)

    W1 = model[0].weight.detach().numpy()
    W2 = model[3].weight.detach().numpy()
    Wf = model[8].weight.detach().numpy()
    np.savez(HERE / "gesture_weights_phone_float.npz", conv1=W1, conv2=W2, fc=Wf)

    # int8 for the chip: the same steps as gesture_quantize.py
    big = np.percentile(np.abs(X_train), 99.9)
    s_in = int(127 // big)
    W1q, W2q, Wfq = quantize_weights(W1), quantize_weights(W2), quantize_weights(Wf)
    Xq = to_int8(X_train[::10], s_in)
    shift1 = pick_shift([conv_acc(x, W1q) for x in Xq])
    h1 = [maxpool(relu_quant(conv_acc(x, W1q), shift1)) for x in Xq]
    shift2 = pick_shift([conv_acc(h, W2q) for h in h1])
    pred_q = np.array([np.argmax(golden_forward(x, W1q, W2q, Wfq, shift1, shift2))
                       for x in to_int8(X_test, s_in)])
    print(f"\nint8: s_in {s_in} (99.9% of inputs within +-{big:.1f}), shift1 {shift1}, shift2 {shift2}")
    report(f"YOUR REAL takes, int8 (what the chip computes)", pred_q, y_test)
    np.savez(HERE / "gesture_weights_phone_int8.npz", W1q=W1q, W2q=W2q, Wfq=Wfq,
             s_in=s_in, shift1=shift1, shift2=shift2, channels=channels)
    print("\nsaved gesture_weights_phone_float.npz and gesture_weights_phone_int8.npz")


if __name__ == "__main__":
    main()
