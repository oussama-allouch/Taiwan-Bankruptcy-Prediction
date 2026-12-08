# 1. Imports and dataset
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler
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

X = df.drop(columns="Bankrupt?")
y = df["Bankrupt?"].astype(int)
print("Original predictor shape:", X.shape)
print("Class counts (0 = healthy, 1 = bankrupt):")
print(y.value_counts().sort_index())

# 2. Train/test split and convolutional preprocessing
def convolutional_autoencoder(train, test, epochs=80):
    if train.shape[1] != 95:
        raise ValueError("The convolutional autoencoder expects 95 predictor columns.")

    torch.manual_seed(SEED)
    encoder = nn.Sequential(
        nn.Conv1d(1, 16, kernel_size=9, stride=2, padding=4),
        nn.Tanh(),
        nn.Conv1d(16, 16, kernel_size=9, stride=2, padding=4),
        nn.Tanh(),
        nn.Conv1d(16, 1, kernel_size=15),
        nn.Tanh(),
    )
    decoder = nn.Sequential(
        nn.ConvTranspose1d(1, 16, kernel_size=15),
        nn.Tanh(),
        nn.ConvTranspose1d(16, 16, kernel_size=9, stride=2, padding=4, output_padding=1),
        nn.Tanh(),
        nn.ConvTranspose1d(16, 1, kernel_size=9, stride=2, padding=4),
    )
    model = nn.Sequential(encoder, decoder)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    mse = nn.MSELoss()
    # Each company is a separate sample with one channel and 95 positions.
    train_input = torch.as_tensor(train, dtype=torch.float32).unsqueeze(1)
    test_input = torch.as_tensor(test, dtype=torch.float32).unsqueeze(1)
    loss_curve = []

    for _ in range(epochs):
        squared_error = 0.0
        for indices in torch.randperm(len(train_input)).split(128):
            batch = train_input[indices]
            optimizer.zero_grad()
            loss = mse(model(batch), batch)
            loss.backward()
            optimizer.step()
            squared_error += loss.item() * len(batch)
        loss_curve.append(squared_error / len(train_input))

    model.eval()
    with torch.no_grad():
        train_code = encoder(train_input)
        test_code = encoder(test_input)
        train_mse = mse(decoder(train_code), train_input).item()
        test_mse = mse(decoder(test_code), test_input).item()
    print(f"Conv AE 10 train MSE: {train_mse:.5f} | test MSE: {test_mse:.5f}")
    return train_code.squeeze(1).numpy(), test_code.squeeze(1).numpy(), loss_curve

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
input_transformer = QuantileTransformer(output_distribution="normal", random_state=SEED)
X_train_transformed = input_transformer.fit_transform(X_train)
X_test_transformed = input_transformer.transform(X_test)

X_train_encoded, X_test_encoded, conv_loss_curve = convolutional_autoencoder(
    X_train_transformed, X_test_transformed
)
test_centered = X_test_transformed - X_train_transformed.mean(axis=0)
print(f"Train-mean baseline test MSE: {np.mean(test_centered ** 2):.5f}")

feature_scaler = StandardScaler()
X_train = feature_scaler.fit_transform(X_train_encoded)
X_test = feature_scaler.transform(X_test_encoded)
y_train = y_train.to_numpy()
y_test = y_test.to_numpy()

# Create balanced training indices once, then reuse them for all classifiers.
majority = np.where(y_train == 0)[0]
minority = np.where(y_train == 1)[0]
minority_resampled = resample(minority, replace=True,
    n_samples=len(majority), random_state=SEED)
balanced = np.concatenate([majority, minority_resampled])
balanced = np.random.RandomState(SEED).permutation(balanced)

print("Learned feature shapes. Train:", X_train.shape, "Test:", X_test.shape)
print("Balanced training class counts:", np.bincount(y_train[balanced]))

# 3. Evaluation function
results = []
predictions = []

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
    results.append(row)
    predictions.append((name, pred))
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

# 6. Experiment 3 — AE (3) + SVM
def dense_autoencoder(train, test, hidden_layers, max_iter=400):
    ae = MLPRegressor(hidden_layer_sizes=hidden_layers, activation="tanh",
        solver="adam", max_iter=max_iter, random_state=SEED)
    ae.fit(train, train)

    encoder_depth = (len(hidden_layers) + 1) // 2

    def encode(data):
        for weights, bias in zip(ae.coefs_[:encoder_depth], ae.intercepts_[:encoder_depth]):
            data = np.tanh(data @ weights + bias)
        return data

    train_mse = np.mean((train - ae.predict(train)) ** 2)
    test_mse = np.mean((test - ae.predict(test)) ** 2)
    latent_dim = hidden_layers[encoder_depth - 1]
    print(f"AE {latent_dim} train MSE: {train_mse:.5f} | test MSE: {test_mse:.5f}")
    return encode(train), encode(test), ae

X_train_ae3, X_test_ae3, ae3 = dense_autoencoder(X_train, X_test, (3,))
evaluate("AE 3 + SVM", SVC(kernel="rbf", C=1, gamma="scale"),
    X_train_ae3, X_test_ae3)

# 7. Experiment 4 — AE (5) + SVM
X_train_ae5, X_test_ae5, ae5 = dense_autoencoder(X_train, X_test, (5,))
evaluate("AE 5 + SVM", SVC(kernel="rbf", C=1, gamma="scale"),
    X_train_ae5, X_test_ae5)

# 8. Experiment 5 — MLP classifier
mlp = MLPClassifier(hidden_layer_sizes=(16,), activation="relu",
    solver="adam", max_iter=400, random_state=SEED)
evaluate("MLP", mlp, X_train, X_test)

# 9. Results and comparison
comparison = pd.DataFrame(results)
comparison.to_csv(RESULTS / "comparison.csv", index=False)
print("\nFinal comparison:")
print(comparison.round(4).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, (name, pred) in zip(axes.flat, predictions):
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=[0, 1],
        display_labels=["Healthy", "Bankrupt"], ax=ax, colorbar=False)
    ax.set_title(name)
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

fig, (ax_preprocess, ax_downstream) = plt.subplots(1, 2, figsize=(11, 4))
ax_preprocess.plot(np.arange(1, len(conv_loss_curve) + 1), conv_loss_curve)
ax_preprocess.set_title("Convolutional AE (95 to 10)")
ax_preprocess.set_xlabel("Epoch")
ax_preprocess.set_ylabel("Reconstruction MSE")
ax_downstream.plot(ae3.loss_curve_, label="AE 3")
ax_downstream.plot(ae5.loss_curve_, label="AE 5")
ax_downstream.set_title("Downstream AEs")
ax_downstream.legend()
ax_downstream.set_xlabel("Iteration")
ax_downstream.set_ylabel("Training loss")
fig.tight_layout()
fig.savefig(RESULTS / "ae_loss.png", dpi=150)
plt.show()
