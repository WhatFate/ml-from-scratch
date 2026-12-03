# ml-from-scratch

Machine learning algorithms implemented from scratch with NumPy and compared with scikit-learn.

## What's inside

- **Linear regression**: gradient descent with MSE loss.
- **Logistic regression**: numerically stable sigmoid, log loss, and gradient descent.
- **k-nearest neighbors**: Euclidean and Manhattan distance, majority vote.
- **Decision tree**: recursive splitting, Gini impurity, and Entropy.
- **Metrics and baselines**: MSE, MAE, accuracy, precision, recall, F1, distance functions, min-max scaling, and simple baseline models.

## Results

The notebooks use the same synthetic dataset (500 samples, 4 features, 30% positive class) to investigate different classification algorithms.

Each model is implemented from scratch and compared with scikit-learn.

The experiments cover:
- Model performance compared with a majority-class baseline.
- Prediction agreement with scikit-learn.
- The effects of feature scaling and irrelevant features.
- The impact of model-specific hyperparameters.

See the notebooks for evaluation results, experiments, and plots.

## Project structure

```
ml-from-scrtch/
│
├── notebooks/                         # Comparison of my models and scikit-learn
│   ├── 01_linear_regression.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_knn.ipynb
│   └── 04_decision_tree.ipynb
│
├── src/                               # My models and metrics
│   ├── __init__.py
│   ├── baseline.py
│   ├── decision_tree.py
│   ├── knn.py
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── metrics.py
│   └── preprocessing.py
│
├── .gitignore
├── LICENSE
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

- Decision tree
- Gradient checking tests
- Feature scaling for gradient descent models
- L2 regularization
- Experiments with the learning rate