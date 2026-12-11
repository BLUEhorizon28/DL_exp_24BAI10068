import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

torch.manual_seed(42)
np.random.seed(42)

os.makedirs("outputs", exist_ok=True)


class IrisANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 12),
            nn.ReLU(),
            nn.Linear(12, 3),
        )

    def forward(self, x):
        return self.net(x)


def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    # Demonstrate one-hot encoding explicitly for categorical cross-entropy
    ohe = OneHotEncoder(sparse_output=False)
    y_train_oh = ohe.fit_transform(y_train.reshape(-1, 1)).astype(np.float32)

    X_tr_t = torch.from_numpy(X_train)
    y_tr_oh_t = torch.from_numpy(y_train_oh)
    X_te_t = torch.from_numpy(X_test)

    model = IrisANN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    epochs = 100
    losses, accs = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr_t)
        probs = F.softmax(logits, dim=1)
        # Categorical Cross-Entropy using one-hot targets
        loss = -torch.mean(torch.sum(y_tr_oh_t * torch.log(probs + 1e-8), dim=1))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            te_preds = F.softmax(model(X_te_t), dim=1).argmax(dim=1).numpy()
            acc = accuracy_score(y_test, te_preds)
            accs.append(acc)

    cm = confusion_matrix(y_test, te_preds)
    print(f"Final Categorical Cross-Entropy Loss: {losses[-1]:.4f}")
    print(f"Test Accuracy: {accs[-1] * 100:.2f}%")
    print("Confusion Matrix:\n", cm)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=180)
    axes[0].plot(range(1, epochs + 1), losses, color="#1f77b4", label="Loss")
    axes[0].set_title("Iris ANN - Categorical Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=iris.target_names, yticklabels=iris.target_names, ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (Acc: {accs[-1]*100:.1f}%)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig("outputs/exp4_iris_results.png")
    plt.close()

    results = {
        "test_accuracy": round(accs[-1] * 100, 2),
        "final_loss": round(losses[-1], 4),
        "confusion_matrix": cm.tolist(),
    }
    with open("outputs/exp4_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
