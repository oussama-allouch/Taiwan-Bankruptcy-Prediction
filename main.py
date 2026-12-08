# 1. Imports and dataset
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.utils import resample
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, ConfusionMatrixDisplay)

SEED = 42
DATA = Path("data/data.csv")
RESULTS = Path("results")
DATA.parent.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

if not DATA.exists():
    print("Downloading the official UCI dataset...")
    archive = DATA.parent / "uci_dataset.zip"
    try:
        urlretrieve("https://archive.ics.uci.edu/static/public/572/taiwanese%2Bbankruptcy%2Bprediction.zip", archive)
        with ZipFile(archive) as z:
            name = next(n for n in z.namelist() if Path(n).name == "data.csv")
            DATA.write_bytes(z.read(name))
    except Exception as error:
        raise RuntimeError("Download failed. Download data.csv from the UCI dataset page and place it in data/.") from error
    finally:
        archive.unlink(missing_ok=True)

df = pd.read_csv(DATA)
df.columns = df.columns.str.strip()

features = [
    "ROA(C) before interest and depreciation before interest",
    "Operating Gross Margin",
    "Operating Profit Rate",
    "Debt ratio %",
    "Borrowing dependency",
    "Working Capital to Total Assets",
    "Retained Earnings to Total Assets",
    "Net Income to Total Assets",
    "Cash Flow to Total Assets",
    "Current Liability to Assets"
]
X = df[features]
y = df["Bankrupt?"].astype(int)
print("Selected data shape:", X.shape)
print("Class counts (0 = healthy, 1 = bankrupt):")
print(y.value_counts().sort_index())

# 2. Train/test split and scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
y_train = y_train.to_numpy()
y_test = y_test.to_numpy()

# Create balanced training indices once, then reuse them for all classifiers.
majority = np.where(y_train == 0)[0]
minority = np.where(y_train == 1)[0]
minority_resampled = resample(minority, replace=True,
    n_samples=len(majority), random_state=SEED)
balanced = np.concatenate([majority, minority_resampled])
balanced = np.random.RandomState(SEED).permutation(balanced)

print("Train:", X_train.shape, "Test:", X_test.shape)
print("Balanced training class counts:", np.bincount(y_train[balanced]))

# 3. Evaluation function
results = []
fig, axes = plt.subplots(2, 3, figsize=(13, 8))

def evaluate(name, model, train, test):
    model.fit(train[balanced], y_train[balanced])
    pred = model.predict(test)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(test)
    else:
        scores = model.predict_proba(test)[:, 1]

    row = {
        "Experiment": name,
        "Dimensions": train.shape[1],
        "Accuracy": accuracy_score(y_test, pred),
        "Balanced accuracy": balanced_accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, scores),
        "Average precision": average_precision_score(y_test, scores)
    }
    ax = axes.flat[len(results)]
    results.append(row)
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=[0, 1],
        display_labels=["Healthy", "Bankrupt"], ax=ax, colorbar=False)
    ax.set_title(name)
    print(name, "| F1:", round(row["F1"], 4), "| Recall:", round(row["Recall"], 4))

# 4. Experiment 1 — SVM alone
svm = SVC(kernel="rbf", C=1, gamma="scale")
evaluate("SVM", svm, X_train, X_test)

# 5. Experiment 2 — PCA (3) + SVM
pca = PCA(n_components=3)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)
print("Explained variance:", round(pca.explained_variance_ratio_.sum(), 4))
evaluate("PCA 3 + SVM", SVC(kernel="rbf", C=1, gamma="scale"),
    X_train_pca, X_test_pca)

# 6. Simple undercomplete autoencoder
def autoencoder(train, test, latent_dim):
    ae = MLPRegressor(hidden_layer_sizes=(latent_dim,), activation="tanh",
        solver="adam", max_iter=400, random_state=SEED)
    ae.fit(train, train)  # Learn to reconstruct the input, without labels.

    # Extract the bottleneck representation, not the reconstructed output.
    Z_train = np.tanh(train @ ae.coefs_[0] + ae.intercepts_[0])
    Z_test = np.tanh(test @ ae.coefs_[0] + ae.intercepts_[0])

    train_mse = np.mean((train - ae.predict(train)) ** 2)
    test_mse = np.mean((test - ae.predict(test)) ** 2)
    print("AE", latent_dim, "train MSE:", round(train_mse, 5),
          "test MSE:", round(test_mse, 5))
    return Z_train, Z_test, ae

# 7. Experiment 3 — AE (3) + SVM
X_train_ae3, X_test_ae3, ae3 = autoencoder(X_train, X_test, 3)
evaluate("AE 3 + SVM", SVC(kernel="rbf", C=1, gamma="scale"),
    X_train_ae3, X_test_ae3)

# 8. Experiment 4 — AE (5) + SVM
X_train_ae5, X_test_ae5, ae5 = autoencoder(X_train, X_test, 5)
evaluate("AE 5 + SVM", SVC(kernel="rbf", C=1, gamma="scale"),
    X_train_ae5, X_test_ae5)

# 9. Experiment 5 — MLP classifier
mlp = MLPClassifier(hidden_layer_sizes=(16,), activation="relu",
    solver="adam", max_iter=400, random_state=SEED)
evaluate("MLP", mlp, X_train, X_test)

# 10. Results and comparison
comparison = pd.DataFrame(results)
comparison.to_csv(RESULTS / "comparison.csv", index=False)
print("\nFinal comparison:")
print(comparison.round(4).to_string(index=False))

axes.flat[5].axis("off")
fig.tight_layout()
fig.savefig(RESULTS / "confusion_matrices.png", dpi=150)
plt.show()

ax = comparison.set_index("Experiment")[["Precision", "Recall", "F1", "Average precision"]].plot(
    kind="bar", figsize=(10, 5), rot=0, ylim=(0, 1))
ax.set_ylabel("Score")
ax.set_title("Bankruptcy detection performance")
plt.tight_layout()
plt.savefig(RESULTS / "comparison.png", dpi=150)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(ae3.loss_curve_, label="AE 3")
plt.plot(ae5.loss_curve_, label="AE 5")
plt.xlabel("Iteration")
plt.ylabel("Training loss")
plt.title("Autoencoder training loss")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "ae_loss.png", dpi=150)
plt.show()
