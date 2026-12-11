import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

os.makedirs("outputs", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MNIST_ANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    model = MNIST_ANN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 8
    train_losses, test_accs = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        epoch_loss = running_loss / len(train_ds)

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
        acc = correct / len(test_ds)
        train_losses.append(epoch_loss)
        test_accs.append(acc)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {epoch_loss:.4f} | Test Accuracy: {acc * 100:.2f}%")

    # Plot training loss and test accuracy
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=180)
    axes[0].plot(range(1, epochs + 1), train_losses, marker="o", color="#1f77b4")
    axes[0].set_title("MNIST ANN - Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(range(1, epochs + 1), [a * 100 for a in test_accs], marker="s", color="#2ca02c")
    axes[1].set_title("MNIST ANN - Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/exp1_mnist_curves.png")
    plt.close()

    # Sample predictions grid
    model.eval()
    x_sample, y_sample = next(iter(test_loader))
    with torch.no_grad():
        preds = model(x_sample[:10].to(device)).argmax(dim=1).cpu().numpy()

    fig, axes = plt.subplots(2, 5, figsize=(9.0, 3.8), dpi=180)
    for i, ax in enumerate(axes.flat):
        ax.imshow(x_sample[i].squeeze().numpy(), cmap="gray")
        ax.set_title(f"True: {y_sample[i].item()} | Pred: {preds[i]}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Sample MNIST Digit Predictions", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/exp1_mnist_samples.png")
    plt.close()

    results = {
        "final_test_accuracy": round(test_accs[-1] * 100, 2),
        "final_train_loss": round(train_losses[-1], 4),
        "epochs": epochs,
        "device": str(device),
    }
    with open("outputs/exp1_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Final Test Accuracy: {results['final_test_accuracy']:.2f}%")


if __name__ == "__main__":
    main()
