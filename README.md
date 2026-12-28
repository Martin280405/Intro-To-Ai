# IN3062 Introduction to AI: Airbnb London price prediction

Group coursework predicting the nightly price of London Airbnb listings (a regression problem).

## Data

We use the Inside Airbnb London listings file (`listings.csv.gz`) from https://insideairbnb.com/get-the-data/.

**The data is not stored in this repository.** To reproduce our work:

1. Download `listings.csv.gz` for London from the link above.
2. Put it in the same folder as the notebooks, named exactly `listings.csv.gz`.
3. Run `01_cleaning.ipynb`. It writes `listings_clean.csv` (58,895 rows, 52 columns).

Both data files are listed in `.gitignore` so they are never committed.

## How to run

| Order | File | What it does |
|---|---|---|
| 1 | `01_cleaning.ipynb` | Cleans the raw file and saves `listings_clean.csv` |
| 2 | `prep.py` | Shared encoding, host-grouped train/validation/test split and imputation |
| 3 | `02_encoding_baseline_v2.ipynb` | Median baseline, linear regression, random forest |
| 4 | `04_nn_baseline_and_tuning.ipynb` | Neural network baseline and controlled tuning (3 seeds), saves to `nn_review_outputs/` |
| 5 | `05_nn_validation_and_error_analysis.ipynb` | Compares the network with the baselines and analyses its errors (run 04 first) |
| 6 | `06_robustness.ipynb` | Seed, re-split and cross-validation stability, learning curve, noise test, random forest tuning; saves to `robustness_outputs/` |
| 7 | `07_clustering.ipynb` | K-means clustering and PCA on the training set, with a price comparison across clusters |

Requires Python 3.11 with pandas, numpy, scikit-learn, matplotlib and Jupyter. TensorFlow/Keras is needed for notebooks 04 and 05.

## Shared data preparation (important for everyone)

Everyone loads the data the same way, so all results are comparable:

```python
from prep import load_data
d = load_data()
X_train, X_val, X_test = d["X_train"], d["X_val"], d["X_test"]
y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]
Xtr = d["scaler"].transform(X_train)   # scaled copy, for linear models and neural networks
```

Rules we follow:

- **Do not make your own train/test split.** `load_data()` gives the identical split to everyone.
- **The split is by host.** `host_group` is an anonymous host number (the real Airbnb host ID is removed). It is used only to keep each host's listings in one set, so no host appears in both training and test data. It is never a model feature.
- Imputation medians and the scaler are fitted on the training set only.
- Models are compared on the **validation set**. The **test set is used once**, at the very end, for the final model.
- The target is `log1p(price)`. Predictions are converted back with `expm1`, and RMSE, MAE and R² are reported in dollars.

## Cleaning summary

- 91,954 listings in the raw file. 15 columns are completely empty and removed.
- Identifiers, free text, URLs and price-derived columns (`price_quote_*`, `estimated_revenue_l365d`) are dropped to avoid leakage.
- Listings without a price are removed (32,049), then listings outside $20 to $1,000 (1,010). 58,895 remain.
- Reviews: `has_reviews` flag added, missing `reviews_per_month` set to 0, raw review dates dropped.

## Results so far (validation set)

| Model | RMSE ($) | MAE ($) | R² |
|---|---|---|---|
| Median baseline | 159.58 | 107.94 | -0.044 |
| Linear regression | 107.45 | 61.63 | 0.527 |
| Random forest | 95.42 | 54.82 | 0.627 |

## Clustering findings (training set)

K-means with k = 4 on 8 scaled features, shown in 2D with PCA (about 44% of variance explained). The silhouette score is about 0.16, so the clusters overlap.

| Cluster | Description | Listings | Median price ($) |
|---|---|---|---|
| 0 | Larger homes | 8,989 | 330 |
| 1 | Smaller homes, low location score | 1,591 | 135 |
| 2 | Smaller homes, high availability | 17,531 | 143 |
| 3 | Smaller homes, low availability | 13,700 | 143 |

## Contributors

Yassin Tabibi, Martin Metodiev, Zayd Motiwala, Eren Erguvan. Each person commits their own work under their own GitHub account.
