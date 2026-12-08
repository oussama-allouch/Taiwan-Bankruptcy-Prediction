# Taiwan Bankruptcy Prediction — 10 learned features

A machine learning project that uses PyTorch for convolutional preprocessing and scikit-learn for the downstream experiments.

## Run

Use Python 3.10 or newer. Open a terminal in this project folder:

```bash
python -m pip install -r requirements.txt
python main.py
```

Or run `jupyter notebook`, open `bankruptcy_experiments.ipynb` and choose Run All. The notebook and script contain the same experiments; you only need to run one of them. Close each plot window to continue if using the script interactively.

## Dataset

Taiwanese Bankruptcy Prediction (UCI, 2020), DOI: https://doi.org/10.24432/C5004D, CC BY 4.0. Source: https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction

6,819 rows, 95 original financial features; 220 bankrupt (1) and 6,599 healthy (0). The CSV is downloaded automatically on the first run. If the download fails, use the official page's Download button, extract `data.csv` and put it in the `data/` folder.

## Preprocessing

The input includes all 95 financial predictors. After the stratified train/test split, a quantile transformer maps the training predictors to a normal distribution based on their ranks. The fitted transformation is reused for the test data to limit the influence of extreme values. A 1D convolutional autoencoder is then fitted on the transformed training predictors. Each company is a separate input of length 95. Learned kernels slide over the features in CSV column order. Three convolutions reduce the length from 95 to 48 to 24 to 10, and transposed convolutions reconstruct the 95 inputs. Adjacent columns share a receptive field, so column order can affect the results. The ten bottleneck activations are standardized and passed to every experiment.

Test reconstruction MSE is reported in quantile-transformed feature space alongside a baseline that predicts the training mean for every predictor. This measures how much of the input the compressed representation can reconstruct.

## Experiments

| Experiment | Input dimensions | Classifier |
|---|---:|---|
| SVM alone | 10 | RBF SVM |
| PCA + SVM | 3 | RBF SVM |
| Undercomplete AE + SVM | 3 | RBF SVM |
| Undercomplete AE + SVM | 5 | RBF SVM |
| MLP alone | 10 | 1 hidden layer (16 neurons, ReLU) |

The two downstream dense autoencoders have architectures 10 -> 3 -> 10 and 10 -> 5 -> 10. They are trained to reconstruct standardized inputs using an MLPRegressor with tanh hidden activation, linear output and squared error. Only the hidden activations are passed to the SVM. Both use Adam.

All experiments use the same stratified 80/20 split and seed 42. The quantile transformer, the bottleneck scaler, PCA and all three autoencoders are fitted on the original training data only. Classifier training is balanced with random oversampling of the minority class, using the same row indices across experiments. The test set keeps its original class distribution. Classifier settings are fixed across runs.

## Output

- `results/comparison.csv`: accuracy, balanced accuracy, precision, recall, F1, ROC AUC and average precision.
- `results/confusion_matrices.png`: all five confusion matrices.
- `results/comparison.png`: comparison of precision, recall, F1 and average precision.
- `results/ae_loss.png`: training loss curves for the preprocessing and downstream autoencoders.

The script also prints PCA explained variance and AE reconstruction MSE. Metrics for precision, recall and F1 refer to the bankrupt class (1). Recall measures the fraction of bankrupt companies identified, while precision measures the fraction of predicted bankrupt companies that are actually bankrupt. F1 balances precision and recall. Average precision summarizes the precision-recall curve and is useful for rare events. Accuracy alone can be misleading: always predicting healthy yields about 96.8% accuracy on the original dataset.

The executed notebook and its PDF include the results on the official dataset. Use validation data or cross-validation to select model settings and decision thresholds before evaluating a final model on the test set.
