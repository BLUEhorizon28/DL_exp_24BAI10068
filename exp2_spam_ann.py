import os
import json
import urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

torch.manual_seed(42)
np.random.seed(42)

os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)


class SpamANN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def main():
    sms_path = os.path.join("data", "sms.tsv")
    if not os.path.exists(sms_path):
        url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
        urllib.request.urlretrieve(url, sms_path)

    df = pd.read_csv(sms_path, sep="\t", header=None, names=["label", "message"])
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        df["message"], df["target"].values, test_size=0.2, random_state=42, stratify=df["target"]
    )

    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
    X_train = vectorizer.fit_transform(X_train_txt).toarray().astype(np.float32)
    X_test = vectorizer.transform(X_test_txt).toarray().astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = SpamANN(X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 12
    losses = []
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
        losses.append(ep_loss)
        print(f"Epoch {epoch:2d}/{epochs} | BCE Loss: {ep_loss:.4f}")

    model.eval()
    with torch.no_grad():
        probs = model(torch.from_numpy(X_test)).squeeze().numpy()
    y_pred = (probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n=== Test Evaluation ===")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall   : {rec * 100:.2f}%")
    print("Confusion Matrix:\n", cm)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=180)
    axes[0].plot(range(1, epochs + 1), losses, marker="o", color="#1f77b4")
    axes[0].set_title("Spam ANN - Training BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"], ax=axes[1])
    axes[1].set_title("Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig("outputs/exp2_spam_results.png")
    plt.close()

    results = {
        "dataset_size": len(df),
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "confusion_matrix": cm.tolist(),
    }
    with open("outputs/exp2_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
