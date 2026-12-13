
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import TemperatureNet

# 1. Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# 2. dataset loading 

df = pd.read_csv("temperature_data.csv")

required = ["x", "y", "z", "t", "temperature"]
assert all(c in df.columns for c in required), "Missing columns!"
assert not df[required].isna().any().any(), "Dataset contains missing values!"

X = df[["x", "y", "z", "t"]].to_numpy(dtype=np.float32)
y = df[["temperature"]].to_numpy(dtype=np.float32)

#  normalization
 
X[:, 3] /= 10.0
y = (y - 300.0) / 100.0

X = torch.tensor(X)
y = torch.tensor(y)

# 3. Train/test split (80/20)

indices = torch.randperm(len(X))
split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx = indices[split:]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 4. Initialize model

model = TemperatureNet()

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. Training

epochs = 1000
loss_history = []

print("\nTraining started...")

for epoch in range(epochs):
    model.train()

    predicted = model(X_train)
    loss = criterion(predicted, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.6f}")

# 6. Evaluation on held-out data

model.eval()

with torch.no_grad():
    predicted_test = model(X_test)

    # Convert back to Celsius
    actual_c = y_test * 100.0 + 300.0
    predicted_c = predicted_test * 100.0 + 300.0

    mae = torch.mean(torch.abs(predicted_c - actual_c))
    rmse = torch.sqrt(torch.mean((predicted_c - actual_c) ** 2))

print(f"\nTest MAE: {mae.item():.3f} °C")
print(f"Test RMSE: {rmse.item():.3f} °C")

# 7. Save model checkpoint

torch.save({
    "model_state_dict": model.state_dict(),
    "architecture": "4-64-64-64-1",
    "input_time_scale": 10.0,
    "temperature_offset": 300.0,
    "temperature_scale": 100.0,
}, "temperature_model.pth")

print("\nModel saved: temperature_model.pth")

# 8. Save predictions

results = pd.DataFrame({
    "actual_temperature": actual_c.numpy().flatten(),
    "predicted_temperature": predicted_c.numpy().flatten()
})

results.to_csv("predictions.csv", index=False)

# 9. Training loss graph


plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.title("AeroTwin - Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss (normalized)")
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("training_loss.png", dpi=150)
plt.close()

# 10. Actual vs predicted graph


plt.figure(figsize=(7, 6))

plt.scatter(
    actual_c.numpy(),
    predicted_c.numpy(),
    alpha=0.35,
    s=12
)

low = min(actual_c.min().item(), predicted_c.min().item())
high = max(actual_c.max().item(), predicted_c.max().item())

plt.plot([low, high], [low, high], "k--", label="Perfect prediction")
plt.xlabel("Actual Temperature (°C)")
plt.ylabel("Predicted Temperature (°C)")
plt.title("AeroTwin - Actual vs Predicted")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()

print("Saved predictions.csv")
print("Saved training_loss.png")
print("Saved actual_vs_predicted.png")
print("\n COMPLETED!")
