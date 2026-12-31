# Regression & Classification — Lab 3 (Part A)

Alexandria University, Faculty of Engineering — Introduction to AI (Fall 2026).

## Problem 1: Regression ([`Lab3AProb1.ipynb`](./Lab3AProb1.ipynb))

House price prediction on the **California Houses** dataset using **Linear Regression** with and without **L1 Regularization (Lasso)**, implemented from scratch in NumPy and trained with **Batch Gradient Descent** and **Stochastic Gradient Descent** (Numba-accelerated).

### Dataset & Preprocessing

- **Source:** [California Houses dataset](https://drive.google.com/file/d/1uKJQD-SxBI6XqUnyRXv6GKrex0Y9QYKk/view) (`California_Houses.csv`) — 20,640 samples (after `.dropna()`), predicting `Median_House_Value` (USD) from 13 numeric features (`Median_Income`, `Median_Age`, `Tot_Rooms`, `Tot_Bedrooms`, `Population`, `Households`, `Latitude`, `Longitude`, `Distance_to_coast`, `Distance_to_LA`, `Distance_to_SanDiego`, `Distance_to_SanJose`, `Distance_to_SanFrancisco`).
- **Split:** Randomly split into **70% train (14,448) / 15% validation (3,096) / 15% test (3,096)** using two `train_test_split` calls (`test_size=0.30`, then `test_size=0.50`) with `random_state=42`.
- **Scaling:** Both features (`x_scaler`) and target (`y_scaler`) standardized using `StandardScaler` fitted on the training set only to prevent data leakage. Predictions are inverse-transformed back to USD (`to_dollars`) for MSE and $R^2$ evaluation.

### Models, Optimizers & Tuning

1. **Models (from scratch in NumPy)**
   - `LinearRegression`: minimizes Mean Squared Error $\frac{1}{m}\sum (\hat{y}_i - y_i)^2$ with zero-initialized weights and bias.
   - `L1Regression`: extends `LinearRegression` by adding the L1 penalty $\lambda \sum |w_j|$ to the loss and $\lambda \cdot \text{sign}(w)$ to the weight gradients.

2. **Optimizers**
   - `BatchGD`: full-batch gradient descent (`alpha=0.05`, `tol=1e-6`, `max_passes=10000`) with early stopping on non-finite loss or $|\text{prev} - \text{cur}| < \text{tol}$.
   - `StochasticGD`: per-sample SGD with shuffled epoch permutations (`np.random.default_rng(42)`), Numba-compiled inner epoch loop (`@njit(cache=True)`), `alpha=0.0005`, `tol=1e-6`, `max_passes=5000`, `decay=0.0`.

3. **L1 Regularization Tuning**
   - Tuned `lambda ∈ {0.0001, 0.001, 0.01, 0.1}` on the standardized validation set:
     - **Batch GD:** `best_lam = 0.0001` (validation MSE: `0.36802` scaled).
     - **Stochastic GD:** `best_lam = 0.01` (validation MSE: `0.39695` scaled).

### Results & Training Cost

MSE is reported in USD² across all splits:

| Model | Train MSE | Train $R^2$ | Val MSE | Val $R^2$ | Test MSE | Test $R^2$ | Passes | Time (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear (Batch GD) | **4.75e+09** | **0.6454** | **4.929e+09** | **0.6216** | **4.403e+09** | **0.667** | 1276 | 2.61 |
| L1 `lam=0.0001` (Batch GD) | 4.751e+09 | **0.6454** | 4.93e+09 | 0.6215 | 4.404e+09 | 0.6669 | **1237** | **1.59** |
| Linear (Stochastic GD) | 5.272e+09 | 0.6065 | 5.472e+09 | 0.58 | 4.961e+09 | 0.6248 | 5000 | 7.15 |
| L1 `lam=0.01` (Stochastic GD) | 5.11e+09 | 0.6185 | 5.318e+09 | 0.5918 | 4.717e+09 | 0.6433 | 3449 | 5.17 |

- **Batch GD vs. Stochastic GD:** Batch GD achieved lower MSE and higher $R^2$ across all splits in fewer passes and less wall-clock time, whereas unregularized SGD hit the `5000`-pass cap due to noisy per-sample updates with a fixed learning rate (`decay=0.0`).
- **Effect of L1 Regularization:** With Batch GD, `lam=0.0001` closely matched unregularized Linear Regression while converging slightly faster (`1237` vs `1276` passes). With Stochastic GD, `lam=0.01` improved generalization (test $R^2$ `0.6433` vs `0.6248`), converged earlier (`3449` vs `5000` passes), and shrank weaker standardized weights (e.g., `Households`, `Distance_to_SanDiego`, `Distance_to_SanJose`) near zero.

The notebook also reports the learned standardized weights for all 13 features and a sample inference test comparing actual vs. predicted prices in USD on 5 unseen test houses.

## Problem 2: Classification & Clustering ([`Lab3AProb2.ipynb`](./Lab3AProb2.ipynb))

Music genre classification on the **GTZAN** dataset using a supervised classifier implemented from scratch (**Softmax Regression**) and two unsupervised clustering algorithms adapted as classifiers (**PCA + K-Means** and **PCA + DBSCAN**).

### Dataset & Preprocessing

- **Source:** [GTZAN Music Genre Classification](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification?resource=download) (`features_30_sec.csv`) — 1,000 audio clips (30 s each) across 10 balanced genres (100 clips per genre: `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`), with 0 missing values.
- **Feature Selection:** Dropped `filename` and `length`, retaining 57 numeric audio features and the `label` target column.
- **Encoding & Split:** Genres encoded as integers `0–9` with `LabelEncoder`. Split into **70% train (700) / 15% validation (150) / 15% test (150)** using two stratified `train_test_split` calls with `random_state=42`.
- **Scaling:** Standardized features (zero mean, unit variance) using `StandardScaler` fitted on the training set only, then applied to validation and test sets to prevent data leakage.

### Models & Methodology

1. **Softmax Regression (from scratch in NumPy)**
   - Implements numerically stable softmax, cross-entropy loss, and batch gradient descent (`max_iter=2000`, early-stopping tolerance `tol=1e-7`).
   - Tuned learning rate `alpha ∈ {0.01, 0.05, 0.1, 0.5, 1.0}` on the validation set.
   - **Best hyperparameter:** `alpha = 0.1` (train accuracy: `0.8686`, validation accuracy: `0.7667`).

2. **PCA Dimensionality Reduction**
   - Fitted `PCA(random_state=42)` on scaled training features only.
   - Explained variance thresholds: **12** components (80%), **23** components (90%), and **32** components (95%).

3. **K-Means Classifier**
   - Runs `PCA` + `KMeans(n_init=10, random_state=42)` on training features without labels.
   - Assigns each cluster its majority (most frequent) training genre; predicts validation/test samples via nearest centroid.
   - Tuned `n_comp ∈ {5, 8, 10, 20, 30}` and `k ∈ {10, 20, 30, 40, 60, 80, 100, 150, 200}`.
   - **Best hyperparameters:** `n_comp = 30`, `k = 200` (validation accuracy: `0.6200`).

4. **DBSCAN Classifier**
   - Estimated the `eps` search range from 4th-nearest-neighbor distances on 20-component PCA training data (10th / 50th / 90th percentiles: `2.89 / 3.90 / 5.65`).
   - Runs `PCA` + `DBSCAN` on training features without labels, ignoring noise points (`-1`) when computing majority-vote cluster labels.
   - Predicts validation/test samples by assigning them to the cluster of their nearest core training sample (`db.components_`).
   - Tuned `n_comp ∈ {10, 20, 30}`, `eps ∈ [2.0, 10.0]` (step `0.5`), and `min_samples ∈ {3, 5, 10}`, skipping degenerate runs with fewer than 2 clusters.
   - **Best hyperparameters:** `n_comp = 30`, `eps = 3.0`, `min_samples = 3` (17 clusters, 581 noise points on train, validation accuracy: `0.4333`).

### Test Set Results

Evaluation metrics use macro-averaged precision, recall, and F-score across all 10 genres, alongside full 10×10 confusion matrices in the notebook.

| Model | Accuracy | Precision (macro) | Recall (macro) | F-score (macro) |
| --- | :---: | :---: | :---: | :---: |
| Softmax Regression | **0.7533** | **0.7604** | **0.7533** | **0.7551** |
| PCA + K-Means | 0.6333 | 0.6419 | 0.6333 | 0.6327 |
| PCA + DBSCAN | 0.3933 | 0.4172 | 0.3933 | 0.3517 |

The notebook also includes sample inference comparing predictions across all three models on 8 random test clips (`RandomState(42)`), plus a raw single-clip pipeline demonstration (`scale → predict → inverse_transform`).

## Notes

- Datasets are not tracked in this repository. Update `DATA_PATH` in `Lab3AProb1.ipynb` (`California_Houses.csv`) and the `pd.read_csv(...)` path in `Lab3AProb2.ipynb` (`features_30_sec.csv`) to match your local dataset locations.
