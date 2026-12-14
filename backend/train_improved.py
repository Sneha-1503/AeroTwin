
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import (
    TensorDataset,
    DataLoader,
    WeightedRandomSampler
)

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("temperature_data.csv")

cols = ["x", "y", "z", "t", "temperature"]
assert all(c in df.columns for c in cols)
assert not df[cols].isna().any().any()

X = df[["x", "y", "z", "t"]].to_numpy(
    dtype=np.float32
).copy()

y_celsius = df["temperature"].to_numpy(
    dtype=np.float32
)

# Normalize inputs and target
X[:, 3] /= 10.0
y = ((y_celsius - 300.0) / 100.0).reshape(-1, 1)

X = torch.tensor(X)
y = torch.tensor(y)

# -----------------------------
# 2. Split data
# -----------------------------
# Same initial 80/20 split as original train.py
indices = torch.randperm(len(X))
split = int(0.8 * len(X))

train_pool = indices[:split]
test_idx = indices[split:]

# Separate validation from training
val_count = int(0.2 * len(train_pool))
val_idx = train_pool[:val_count]
train_idx = train_pool[val_count:]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Testing:", len(test_idx))

# -----------------------------
# 3. Balanced temperature sampling
# -----------------------------
train_temp = y_celsius[train_idx.numpy()]

# Temperature categories
bins = [305, 310, 320, 330]

groups = np.digitize(train_temp, bins)
counts = np.bincount(groups, minlength=5)

# Inverse-frequency weights with a cap
raw_weights = 1.0 / np.maximum(counts[groups], 1)
weights = raw_weights / raw_weights.min()
weights = np.minimum(weights, 10.0)

sampler = WeightedRandomSampler(
    weights=torch.tensor(weights, dtype=torch.double),
    num_samples=len(train_idx),
    replacement=True
)

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=128,
    sampler=sampler
)

# -----------------------------
# 4. Neural network
# -----------------------------
class TemperatureNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)


model = TemperatureNet()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=20
)

# -----------------------------
# 5. Improved training
# -----------------------------
epochs = 500
patience = 70
wait = 0

best_val_loss = float("inf")
best_state = None

train_losses = []
val_losses = []

for epoch in range(epochs):

    model.train()

    total_loss = 0.0

    for xb, yb in loader:

        prediction = model(xb)
        loss = criterion(prediction, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(xb)

    train_loss = total_loss / len(train_idx)

    # Validation
    model.eval()

    with torch.no_grad():
        val_prediction = model(X_val)
        val_loss = criterion(val_prediction, y_val).item()

    scheduler.step(val_loss)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss - 1e-7:
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch {epoch+1} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f}"
        )

    if wait >= patience:
        print("Early stopping at epoch", epoch + 1)
        break

# Restore best model
model.load_state_dict(best_state)
model.eval()

# -----------------------------
# 6. Evaluation
# -----------------------------
with torch.no_grad():
    predictions = model(X_test).numpy().flatten()

actual = y_test.numpy().flatten() * 100 + 300
predicted = predictions * 100 + 300

mae = np.mean(np.abs(actual - predicted))
rmse = np.sqrt(np.mean((actual - predicted) ** 2))

print("\nIMPROVED MODEL RESULTS")
print(f"Test MAE: {mae:.3f} C")
print(f"Test RMSE: {rmse:.3f} C")

# High-temperature evaluation
high_mask = actual >= 330

print("High-temperature test samples:", high_mask.sum())

if high_mask.sum() > 0:
    high_mae = np.mean(
        np.abs(actual[high_mask] - predicted[high_mask])
    )
    print(f"High-temperature MAE: {high_mae:.3f} C")

# -----------------------------
# 7. Save outputs
# -----------------------------
torch.save({
    "model_state_dict": model.state_dict(),
    "architecture": "4-64-64-64-1",
    "input_time_scale": 10.0,
    "temperature_offset": 300.0,
    "temperature_scale": 100.0,
}, "temperature_model_improved.pth")

pd.DataFrame({
    "actual_temperature": actual,
    "predicted_temperature": predicted
}).to_csv("predictions_improved.csv", index=False)

# Training graph
plt.figure(figsize=(8, 5))
plt.plot(train_losses, label="Training")
plt.plot(val_losses, label="Validation")
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("AeroTwin - Improved Training")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("improved_training_loss.png", dpi=150)
plt.close()

# Prediction graph
plt.figure(figsize=(7, 6))
plt.scatter(actual, predicted, alpha=0.4, s=12)

low = min(actual.min(), predicted.min())
high = max(actual.max(), predicted.max())

plt.plot(
    [low, high],
    [low, high],
    "k--",
    label="Perfect prediction"
)

plt.xlabel("Actual Temperature (C)")
plt.ylabel("Predicted Temperature (C)")
plt.title("AeroTwin - Improved Predictions")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("improved_predictions.png", dpi=150)
plt.close()

print("\nImproved model and graphs saved!")

