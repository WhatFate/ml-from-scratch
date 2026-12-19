# ml-from-scratch

I implemented machine learning algorithms from scratch using only NumPy and compared my implementations with scikit-learn models.

## What's inside

- **Linear regression**: model parameters optimized using gradient descent with MSE loss
- **Logistic regression**: uses a sigmoid function and log loss, with model parameters optimized using gradient descent.
- **k-nearest neighbors**: calculates Euclidean or Manhattan distances to find the k nearest neighbors using majority voting for classification.
- **Decision tree**: recursively splits data using Gini impurity or entropy as splitting criteria.
- **Bagging**: combines multiple models trained on bootstrap samples to reduce prediction variance.
- **Random Forest**: combines decision trees using bootstrap sampling and random feature selection.
- **Metrics and baselines**: MSE, MAE, accuracy, precision, recall, F1, distance functions, min-max scaling, and simple baseline models.

## Results

The notebooks use synthetic datasets designed for different experiments and model comparisons.

Each model is implemented from scratch and compared with scikit-learn.

The experiments cover:
- Model performance compared with baseline models.
- Prediction agreement with scikit-learn.
- The effects of feature scaling and irrelevant features.
- The impact of model-specific hyperparameters.
- Bias-Variance Tradeoff and prediction stability across multiple training runs.
- The effect of Bagging and Random Forest on prediction variance.
- Out-of-Bag (OOB) evaluation compared with validation accuracy.

See the notebooks for evaluation results, experiments, and plots.

## Project structure

```
ml-from-scrtch/
│
├── notebooks/                         # Comparison of my models and scikit-learn
│   ├── 01_linear_regression.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_knn.ipynb
│   ├── 04_decision_tree.ipynb
│   └── 05_bagging_random_forest.ipynb
│
├── src/                               # My models and metrics
│   ├── __init__.py
│   ├── bagging.py
│   ├── baseline.py
│   ├── decision_tree.py
│   ├── knn.py
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── metrics.py
│   ├── preprocessing.py
│   └── random_forest.py
│
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/WhatFate/ml-from-scratch
cd ml-from-scratch

pip install -r requirements.txt
pip install -e .
```

## Usage

Train a model and make predictions:

```python
import numpy as np
from src.logistic_regression import MyLogisticRegression
from src.metrics import accuracy_score

X = np.random.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

model = MyLogisticRegression(lr=0.1, n_iters=1000).fit(X, y)
predictions = model.predict(X)

print(accuracy_score(y, predictions))
```

The k-NN classifier works the same way. Scale the features first, because the distance is sensitive to feature scale:

```python
from src.knn import KNNClassifier
from src.preprocessing import minmax_scale

X_train_scaled, X_test_scaled = minmax_scale(X_train, X_test)

knn = KNNClassifier(k=3, metric="euclidean").fit(X_train_scaled, y_train)
predictions = knn.predict(X_test_scaled)
```

Run it from the root of the repository.

## Roadmap

- Gradient checking tests
- L2 regularization