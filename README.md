# Taiwan Bankruptcy Prediction — 10 features

A beginner-friendly machine learning project. No TensorFlow or PyTorch required.

## Run

Use Python 3.10 or newer. Open a terminal in this project folder:

```bash
python -m pip install -r requirements.txt
python main.py
```

Or run `jupyter notebook`, open `bankruptcy_experiments.ipynb` and choose Run All. The notebook and script contain the same experiments; you only need to run one of them. Close each plot window to continue if using the script interactively.

## Dataset

Taiwanese Bankruptcy Prediction (UCI, 2020), DOI: https://doi.org/10.24432/C5004D, CC BY 4.0. Source: https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction

6,819 rows, 95 original financial features; 220 bankrupt (1) and 6,599 healthy (0). The CSV is downloaded automatically on the first run. If the download fails, use the official page's Download button, extract `data.csv` and put it in the `data/` folder. The CSV is not bundled because the environment could not fetch it.

The code selects ten fixed financial ratios covering profitability, debt, liquidity and cash flow. See `features` in the first section. They are chosen manually for simplicity, not claimed to be the ten statistically best features.

## Experiments

| Experiment | Input dimensions | Classifier |
|---|---:|---|
| SVM alone | 10 | RBF SVM |
| PCA + SVM | 3 | RBF SVM |
| Undercomplete AE + SVM | 3 | RBF SVM |
| Undercomplete AE + SVM | 5 | RBF SVM |
| MLP alone | 10 | 1 hidden layer (16 neurons, ReLU) |

The autoencoders have architectures 10 -> 3 -> 10 and 10 -> 5 -> 10. They are trained to reconstruct standardized inputs using an MLPRegressor with tanh hidden activation, linear output and squared error. Only the hidden activations are passed to the SVM. Both use Adam.

All experiments use the same stratified 80/20 split and seed 42. The standard scaler, PCA and AEs are fitted on the original training data only. Classifier training is balanced with random oversampling of the minority class, using the same row indices across experiments. The test set keeps its original class distribution. No hyperparameter search is performed.

## Output

- `results/comparison.csv`: accuracy, balanced accuracy, precision, recall, F1, ROC AUC and average precision.
- `results/confusion_matrices.png`: all five confusion matrices.
- `results/comparison.png`: comparison of precision, recall, F1 and average precision.
- `results/ae_loss.png`: AE training loss curves.

The script also prints PCA explained variance and AE reconstruction MSE. Metrics for precision, recall and F1 refer to the bankrupt class (1). Recall measures the fraction of bankrupt companies identified, while precision measures the fraction of predicted bankrupt companies that are actually bankrupt. F1 balances precision and recall. Average precision summarizes the precision-recall curve and is useful for rare events. Accuracy alone can be misleading: always predicting healthy yields about 96.8% accuracy on the original dataset.

There is no precomputed result from the real data in this ZIP. Run the project to generate the metrics. The code was smoke-tested on synthetic data, not used as a substitute for the real dataset. Compare the five models descriptively; a separate validation set or cross-validation would be needed to select/tune a final model without using the test data for that purpose.
