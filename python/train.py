"""Train the tiny digit net: 64 -> 16 -> 10, no biases."""

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 0
torch.manual_seed(SEED)

# ---------------------------------------------------------------- data
# X: (1797, 64) pixel values 0..16 (already small integers, so they fit int8 as-is)
# y: (1797,)    the digit 0..9
X, y = load_digits(return_X_y=True)
idx = np.arange(len(y))

# split into train and test (80% / 20%); idx tracks which original images land in each
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, idx, test_size=0.2, random_state=SEED, stratify=y
)
# turn into torch tensors since this is what our machine understands
x_train_t = torch.tensor(X_train, dtype=torch.float32)
x_test_t = torch.tensor(X_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train)
y_test_t = torch.tensor(y_test)

# ---------------------------------------------------------------- model
# keep bias false as our chip doesn't compute a bias
model = torch.nn.Sequential(
    torch.nn.Linear(64, 16, bias=False),
    torch.nn.ReLU(),
    torch.nn.Linear(16, 10, bias=False),
)

# ---------------------------------------------------------------- training

optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
criterion = torch.nn.CrossEntropyLoss()

epochs = 300
model.train()

for epoch in range(epochs):
    optimizer.zero_grad()

    scores = model(x_train_t)
    loss = criterion(scores, y_train_t)

    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"epoch {epoch}: loss {loss.item():.3f}")


# ---------------------------------------------------------------- check

model.eval()
correct = 0
total = 0
with torch.no_grad():
    outputs = model(x_test_t)

    predicted_classes = torch.argmax(outputs, dim=1)

    total += y_test_t.size(0)
    correct += (predicted_classes == y_test_t).sum().item()

accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy:.2f}")

# ---------------------------------------------------------------- save
# PyTorch stores weights as one row per neuron, chip needs one row per input, so we flip them once when saving, and then every later step can just use x @ W
W1 = model[0].weight.detach().numpy().T
W2 = model[2].weight.detach().numpy().T
np.savez("python/weights_float.npz", W1=W1, W2=W2, test_idx=idx_test)
