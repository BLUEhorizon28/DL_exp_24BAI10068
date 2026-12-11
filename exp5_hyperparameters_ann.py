import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)


def build_model(input_dim, hidden_layers, dropout=0.0):
    layers = []
    prev = input_dim
    for h in hidden_layers:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 1))
    layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


def train_config(X_train, y_train, X_val, y_val, hidden_layers, lr, batch_size, epochs, dropout):
    torch.manual_seed(42)
    model = build_model(X_train.shape[1], hidden_layers, dropout)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    tr_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    tr_losses, val_losses, tr_accs, val_accs = [], [], [], []
    X_tr_t, y_tr_t = torch.from_numpy(X_train), torch.from_numpy(y_train)
    X_va_t, y_va_t = torch.from_numpy(X_val), torch.from_numpy(y_val)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_out = model(X_tr_t).squeeze()
            va_out = model(X_va_t).squeeze()
            tr_losses.append(criterion(tr_out, y_tr_t).item())
            val_losses.append(criterion(va_out, y_va_t).item())
            tr_accs.append(((tr_out >= 0.5).float() == y_tr_t).float().mean().item())
            val_accs.append(((va_out >= 0.5).float() == y_va_t).float().mean().item())

    return {
        "tr_losses": tr_losses,
        "val_losses": val_losses,
        "tr_accs": tr_accs,
        "val_accs": val_accs,
    }


def main():
    data = load_breast_cancer()
    X_train, X_val, y_train, y_val = train_test_split(
        data.data, data.target, test_size=0.25, random_state=42, stratify=data.target
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    y_train = y_train.astype(np.float32)
    y_val = y_val.astype(np.float32)

    configs = [
        {"name": "Underfitting (1x4, lr=0.0005, ep=25)", "hidden": [4], "lr": 0.0005, "bs": 64, "ep": 25, "drop": 0.0},
        {"name": "Balanced + Dropout (32-16, drop=0.3)", "hidden": [32, 16], "lr": 0.001, "bs": 32, "ep": 60, "drop": 0.3},
        {"name": "Overfitting (256-128-64, lr=0.005, no drop)", "hidden": [256, 128, 64], "lr": 0.005, "bs": 16, "ep": 80, "drop": 0.0},
    ]

    summary = []
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2), dpi=180)
    for idx, cfg in enumerate(configs):
        hist = train_config(X_train, y_train, X_val, y_val, cfg["hidden"], cfg["lr"], cfg["bs"], cfg["ep"], cfg["drop"])
        ep_range = range(1, cfg["ep"] + 1)

        axes[0, idx].plot(ep_range, hist["tr_losses"], label="Train Loss")
        axes[0, idx].plot(ep_range, hist["val_losses"], label="Val Loss", linestyle="--")
        axes[0, idx].set_title(cfg["name"], fontsize=8.5)
        axes[0, idx].set_xlabel("Epoch", fontsize=8)
        axes[0, idx].set_ylabel("BCE Loss", fontsize=8)
        axes[0, idx].legend(fontsize=7.5)
        axes[0, idx].grid(True, linestyle="--", alpha=0.4)

        axes[1, idx].plot(ep_range, [a * 100 for a in hist["tr_accs"]], label="Train Acc")
        axes[1, idx].plot(ep_range, [a * 100 for a in hist["val_accs"]], label="Val Acc", linestyle="--")
        axes[1, idx].set_xlabel("Epoch", fontsize=8)
        axes[1, idx].set_ylabel("Accuracy (%)", fontsize=8)
        axes[1, idx].legend(fontsize=7.5)
        axes[1, idx].grid(True, linestyle="--", alpha=0.4)

        row = {
            "config": cfg["name"],
            "train_acc": round(hist["tr_accs"][-1] * 100, 2),
            "val_acc": round(hist["val_accs"][-1] * 100, 2),
            "train_loss": round(hist["tr_losses"][-1], 4),
            "val_loss": round(hist["val_losses"][-1], 4),
        }
        summary.append(row)
        print(f"{row['config']} -> Train Acc: {row['train_acc']}%, Val Acc: {row['val_acc']}%, Train Loss: {row['train_loss']}, Val Loss: {row['val_loss']}")

    plt.suptitle("Effect of Architecture & Hyperparameters (Breast Cancer Wisconsin)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/exp5_hyperparameters.png")
    plt.close()

    with open("outputs/exp5_results.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
