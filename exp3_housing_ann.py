import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

os.makedirs("outputs", exist_ok=True)


class HousingANN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),  # Linear activation for regression
        )

    def forward(self, x):
        return self.net(x)


def main():
    data = fetch_california_housing()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    y_train = y_train.astype(np.float32)
    y_test = y_test.astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    model = HousingANN(X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 40
    train_losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        ep_loss = total_loss / len(train_ds)
        train_losses.append(ep_loss)
        if epoch in (1, 10, 20, 30, 40):
            print(f"Epoch {epoch:2d}/{epochs} | MSE Loss: {ep_loss:.4f}")

    model.eval()
    with torch.no_grad():
        y_pred = model(torch.from_numpy(X_test)).squeeze().numpy()

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print(f"\nTest MAE : {mae:.4f} ($100k units)")
    print(f"Test RMSE: {rmse:.4f} ($100k units)")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=180)
    axes[0].plot(range(1, epochs + 1), train_losses, color="#1f77b4")
    axes[0].set_title("California Housing - Training MSE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].scatter(y_test, y_pred, alpha=0.35, s=12, color="#2ca02c")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[1].plot(lims, lims, "r--", linewidth=1.2, label="Ideal (y = x)")
    axes[1].set_title("Actual vs Predicted House Prices")
    axes[1].set_xlabel("Actual Price ($100k)")
    axes[1].set_ylabel("Predicted Price ($100k)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/exp3_housing_results.png")
    plt.close()

    results = {
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "final_mse_loss": round(float(train_losses[-1]), 4),
    }
    with open("outputs/exp3_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
