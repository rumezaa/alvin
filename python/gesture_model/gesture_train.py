"""Train a small 1D CNN to recognise 8 air-drawn gestures from a 3-axis accelerometer.

Run from this folder (after python gesture_data.py):
    python gesture_train.py

Input:  one gesture = 3 channels (accelerometer x, y, z) x 52 time steps (315 averaged in blocks of 6)
Output: which of the 8 gestures it was (0..7)
Saves the weights to gesture_weights_float.npz and the confusion matrix to confusion.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from gesture_data import GESTURES, load

torch.manual_seed(0)
d = load()


x_train_t = torch.tensor(d["X_train"], dtype=torch.float32)
x_test_t = torch.tensor(d["X_test"], dtype=torch.float32)
y_train_t = torch.tensor(d["y_train"])
y_test_t = torch.tensor(d["y_test"])

# shapes along time: 52 -> conv 48 -> pool 24 -> conv 20 -> pool 10, so 8 x 10 = 80 into the Linear
model = nn.Sequential(
    nn.Conv1d(in_channels=3, out_channels=8, kernel_size=5, stride=1, bias=False),
    nn.ReLU(),
    nn.MaxPool1d(2),
    nn.Conv1d(in_channels=8, out_channels=8, kernel_size=5, stride=1, bias=False),
    nn.ReLU(),
    nn.MaxPool1d(2),
    nn.Flatten(),
    nn.Dropout(0.5),  # training only: randomly zeroes half the 80 inputs each step
    nn.Linear(80, 8, bias=False),
)
print(model(x_train_t[:2]).shape)

epochs = 80
batch_size = 64
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
criterion = torch.nn.CrossEntropyLoss()
model.train()

for epoch in range(epochs):
    perm = torch.randperm(len(x_train_t))
    total = 0
    batches = 0
    for i in range(0, len(perm), batch_size):
        optimizer.zero_grad()
        idx = perm[i : i + batch_size]
        xb, yb = x_train_t[idx], y_train_t[idx]
        scores = model(xb)
        loss = criterion(scores, yb)

        loss.backward()
        optimizer.step()
        batches += 1

        total += loss.item()

    if epoch % 10 == 0:
        print(f"epoch {epoch}: loss {total / batches:.3f}")


model.eval()
with torch.no_grad():
    outputs = model(x_test_t)
    predicted_classes = torch.argmax(outputs, dim=1)
    correct = (predicted_classes == y_test_t).sum().item()
    total = y_test_t.size(0)
    print(f"test accuracy: {100 * correct / total:.2f}% ({correct}/{total})")
    for c in range(8):
        mask = y_test_t == c
        pred_c = predicted_classes[mask]
        total_c = mask.sum().item()
        correct_c = (pred_c == c).sum().item()

        print(f"{GESTURES[c]} acc: {100 * correct_c / total_c :.2f}%")

    cm = torch.zeros(8, 8, dtype=torch.float32)
    for c in range(8):
        cm[c] = torch.bincount(predicted_classes[y_test_t == c], minlength=8)

weights = {
    "conv1": model[0].weight.detach().numpy(),  # (8, 3, 5)
    "conv2": model[3].weight.detach().numpy(),  # (8, 8, 5)
    "fc": model[8].weight.detach().numpy(),  # (8, 80)
}
np.savez(Path(__file__).with_name("gesture_weights_float.npz"), **weights)
print("saved", {k: v.shape for k, v in weights.items()})

# confusion matrix as a picture: row = true gesture, column = predicted gesture
cm_pct = 100 * cm / cm.sum(dim=1, keepdim=True)  # each row as % of that gesture
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(8), GESTURES, rotation=45, ha="right")
ax.set_yticks(range(8), GESTURES)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
for r in range(8):
    for c in range(8):
        n = int(cm[r, c])
        if n:
            ax.text(c, r, n, ha="center", va="center",
                    color="white" if cm_pct[r, c] > 50 else "black", fontsize=9)
fig.colorbar(im, ax=ax, label="% of that true gesture")
ax.set_title("Gesture confusion matrix (test set, counts)")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("confusion.png"), dpi=110)
plt.show()
