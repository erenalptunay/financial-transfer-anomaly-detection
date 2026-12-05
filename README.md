# Financial Transfer Anomaly Detection

Benchmarking **unsupervised** and **supervised** machine learning models for detecting fraudulent transactions in a highly imbalanced financial dataset.

Fraud is rare: in the dataset used here only **0.172%** of transactions are fraudulent. That makes the problem a good test of two very different approaches:

- **Unsupervised anomaly detection.** The model never sees labels and flags transactions that look unlike the rest. This is useful when labelled fraud is scarce or new fraud patterns appear.
- **Supervised classification.** The model learns from labelled fraud cases. It is usually stronger when labels exist, but it is only as good as the labels it was trained on.

The project runs eight models on the same train/test split and reports the same metrics for each, so they can be compared side by side from an interactive CLI.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group, ULB) on Kaggle.

| | |
|---|---|
| Transactions | 284,807 |
| Fraudulent (`Class = 1`) | 492 (0.172%) |
| Features | `Time`, `Amount`, and `V1`–`V28` (PCA-transformed for confidentiality) |
| Target | `Class` (0 = normal, 1 = fraud) |

The dataset is not included in this repository. Download `creditcard.csv` from Kaggle and place it at:

```
data/creditcard.csv
```

## Models

| # | Model | Type | Library | Key settings |
|---|---|---|---|---|
| 1 | Isolation Forest | Unsupervised | PyOD | `contamination=0.007` |
| 2 | K-Nearest Neighbors | Unsupervised | PyOD | `n_neighbors=5`, `method='largest'`, `contamination=0.00172` |
| 3 | Local Outlier Factor | Unsupervised | PyOD | `n_neighbors=20`, `contamination=0.00172` |
| 4 | One-Class SVM | Unsupervised | PyOD | linear kernel, `nu=0.5`, fitted on a 20,000-row sample |
| 5 | Logistic Regression | Supervised | scikit-learn | features scaled with `RobustScaler` |
| 6 | Random Forest | Supervised | scikit-learn | `max_depth=2` |
| 7 | Gradient Boosting | Supervised | scikit-learn | `n_estimators=30`, `max_depth=1`, `learning_rate=1.0` |
| 8 | Linear SVC | Supervised | scikit-learn | `class_weight='balanced'`, `C=0.1` |

For the unsupervised models, `contamination` is set close to the real fraud rate (0.172%), so each model flags roughly that share of transactions as anomalies.

## How it works

1. `main.py` loads `data/creditcard.csv` and splits it into 80% train and 20% test (`random_state=42`).
2. You pick a model from the CLI menu.
3. The model is trained. Unsupervised models fit on the features only; supervised models also use the labels.
4. Predictions on the test set are evaluated with `utils/evaluation.py`.

Note: the LOF model is fitted directly on the test split, so its scores are transductive. All other models are fitted on the train split and evaluated on the held-out test split.

### Metrics

Each run prints:

- **F1 score, precision and recall** for the fraud class. These are the metrics that matter on imbalanced data.
- **ROC-AUC**
- **Accuracy** and the count of correct and incorrect predictions. On this dataset accuracy is misleading: a model that predicts "normal" for every transaction already scores about 99.8%.
- **Confusion matrix**

Training time is printed for each model through the `@timed` decorator in `utils/timer.py`.

## Getting started

Requires Python 3.9+.

```bash
git clone https://github.com/erenalptunay/financial-transfer-anomaly-detection.git
cd financial-transfer-anomaly-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# place creditcard.csv in data/
python main.py
```

Then enter a model number (1–8), or `0` to exit:

```
Unsupervised Models:
1 - Isolation Forest
2 - KNN (K-Nearest Neighbors)
3 - LOF (Local Outlier Factor)
4 - OCSVM (One-Class SVM)

Supervised Models:
5 - Logistic Regression
6 - Random Forest Classifier
7 - Gradient Boosting Classifier
8 - Linear SVC
```

KNN, LOF and OCSVM are distance-based and can take several minutes on the full dataset.

## Project structure

```
.
├── main.py                          # data loading, train/test split, CLI menu
├── models/
│   ├── isolation_forest_model.py
│   ├── knn_model.py
│   ├── lof_model.py
│   ├── ocsvm_model.py
│   ├── logistic_regression_model.py
│   ├── random_forest_model.py
│   ├── gradient_boosting_model.py
│   └── linear_svc.py
├── utils/
│   ├── evaluation.py                # metrics + confusion matrix
│   └── timer.py                     # @timed decorator
├── data/                            # put creditcard.csv here (git-ignored)
└── requirements.txt
```

## Roadmap

- Stratified train/test split so both splits keep the 0.172% fraud ratio
- ROC-AUC and PR-AUC computed from anomaly scores and probabilities instead of hard labels
- Feature scaling for the distance-based models (KNN, LOF, OCSVM)
- Same `contamination` value and the same train/test protocol for every unsupervised model
- A `benchmark.py` script that runs all models in one go and writes a results table

## Tech stack

Python · pandas · NumPy · scikit-learn · PyOD · tabulate
