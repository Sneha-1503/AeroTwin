
import torch
import torch.nn as nn
import pandas as pd
import numpy as np


# 1. Define the neural network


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



# 2. Create model


torch.manual_seed(42)

model = TemperatureNet()

print("AeroTwin Neural Network Created!")
print(model)


# 3. Load the dataset


df = pd.read_csv("temperature_data.csv")

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

required_columns = ["x", "y", "z", "t", "temperature"]

if not all(col in df.columns for col in required_columns):
    raise ValueError(
        "Dataset must contain x, y, z, t, temperature"
    )


# 4. Prepare input and output


X = df[["x", "y", "z", "t"]].to_numpy(
    dtype=np.float32
)

y = df[["temperature"]].to_numpy(
    dtype=np.float32
)

# Scale coordinates/time for neural network
# Assumes x,y,z are within 0-1
# and time is within 0-10 seconds.
X[:, 3] = X[:, 3] / 10.0

# Scale temperature
y = (y - 300.0) / 100.0

X_tensor = torch.tensor(X)
y_tensor = torch.tensor(y)

print("\nInput Shape:", X_tensor.shape)
print("Output Shape:", y_tensor.shape)


# 5. Test a forward prediction


model.eval()

sample = torch.tensor(
    [[0.5, 0.5, 0.5, 0.2]],
    dtype=torch.float32
)

with torch.no_grad():
    prediction = model(sample)

predicted_temperature = (
    prediction.item() * 100.0 + 300.0
)

print("\nSample Input:")
print("x=0.5, y=0.5, z=0.5, t=2 seconds")

print(
    "Untrained Prediction:",
    round(predicted_temperature, 2),
    "degrees Celsius"
)

print("\n Model Test Completed! ")
