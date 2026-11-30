# ml-from-scratch

Machine learning algorithms implemented from scratch with NumPy and compared with scikit-learn.

## What's inside

- **Linear regression**: gradient descent with MSE loss.
- **Logistic regression**: numerically stable sigmoid, log loss, and gradient descent.
- **k-nearest neighbors**: Euclidean and Manhattan distance, majority vote.
- **Metrics and baselines**: MSE, MAE, accuracy, precision, recall, F1, distance functions, min-max scaling, and simple baseline models.

## Results

On a synthetic dataset (1000 samples, 4 features, 30% positive class), logistic regression from scratch:

- reaches 85.5% accuracy, 76.1% precision, and 66.0% recall on the test set;
- makes the same predictions as scikit-learn on 100% of test samples;
- beats the majority-class baseline, which never finds a positive sample (recall 0%)

On the same dataset, k-NN from scratch (k=3):

- reaches 80.5% accuracy, 65.2% precision, and 56.6% recall on the test set;
- makes the same predictions as scikit-learn on 100% of test samples;
- needs feature scaling: with one feature on a 1000x larger scale, accuracy drops to 67.5%, below the majority-class baseline (73.5%), and min-max scaling brings it back to 79.5%;
- loses accuracy as noise features are added: with 100 extra noise features it falls to 68.0%.

See the notebooks for details and plots.

## Project structure

```
ml-from-scrtch/
│
├── notebooks/                         # Comparison of my models and scikit-learn
│   ├── 01_linear_regression.ipynb
│   └── 02_logistic_regression.ipynb
│   └── 03_knn.ipynb
│
├── src/                               # My models and metrics
│   ├── __init__.py
│   ├── baseline.py
│   ├── knn.py
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   └── metrics.py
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