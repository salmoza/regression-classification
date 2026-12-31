# Regression & Classification — Lab 3 (Part A)

Alexandria University, Faculty of Engineering — Introduction to AI (Fall 2026).

## Contents

| Problem | Task | Dataset | File | Status |
| --- | --- | --- | --- | --- |
| Problem 1 | Linear Regression (with & without L1 regularization, batch vs. stochastic gradient descent) | California Houses prices | *TBD* | Pending teammate upload |
| Problem 2 | Softmax Regression, PCA + K-Means, and PCA + DBSCAN clustering-based classification | GTZAN Music Genre Classification (`features_30_sec.csv`) | [`Lab3AProb2.ipynb`](./Lab3AProb2.ipynb) | Uploaded |

## Problem 2 Summary (`Lab3AProb2.ipynb`)

- Drops `filename` and `length` columns, keeping the 57 numeric audio features and `genre` label (10 classes).
- Stratified 70% / 15% / 15% train / validation / test split using `random_state=42`, standardized using training-set mean and standard deviation only.
- **Softmax Regression** implemented from scratch with accuracy, macro precision/recall/F-score, and confusion matrix evaluation.
- **Clustering-based Classification** using PCA (fitted on scaled training data only) followed by:
  - **K-Means** (nearest-centroid prediction with majority-vote cluster labeling)
  - **DBSCAN** (nearest core training sample prediction with majority-vote cluster labeling)
- Includes validation-set hyperparameter tuning, final test evaluation, sample inference on 8 random test clips, and a comparison table.

## Notes

- Datasets are not tracked in this repository. Update the `pd.read_csv(...)` path in `Lab3AProb2.ipynb` to match where `features_30_sec.csv` is stored locally.
