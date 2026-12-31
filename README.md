# Regression & Classification — Lab 3 (Part A)

Alexandria University, Faculty of Engineering — Introduction to AI (Fall 2026).

## Problem 2: Classification & Clustering ([`Lab3AProb2.ipynb`](./Lab3AProb2.ipynb))

Music genre classification on the **GTZAN** dataset using a supervised classifier implemented from scratch (**Softmax Regression**) and two unsupervised clustering algorithms adapted as classifiers (**PCA + K-Means** and **PCA + DBSCAN**).

### Dataset & Preprocessing

- **Source:** GTZAN Music Genre Classification (`features_30_sec.csv`) — 1,000 audio clips (30 s each) across 10 balanced genres (100 clips per genre: `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`), with 0 missing values.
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

- Datasets are not tracked in this repository. Update the `pd.read_csv(...)` path in `Lab3AProb2.ipynb` to match your local location of `features_30_sec.csv`.
