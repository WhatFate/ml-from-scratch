import numpy as np


# ---------- Regression metrics ----------

def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


# ---------- Classification metrics ----------

def accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))

    if TP == 0:
        return 0.0

    FP = np.sum((y_true == 0) & (y_pred == 1))
    return TP / (TP + FP)


def recall_score(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))

    if TP == 0:
        return 0.0

    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP / (TP + FN)


def f1_score(y_true, y_pred):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    if precision == 0 and recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


# ---------- Classification loss ----------

def log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------- Distance functions ----------

def euclidean_distances(x, X_train):
    return np.sqrt(np.sum((x - X_train) ** 2, axis=1))


def manhattan_distances(x, X_train):
    return np.sum(np.abs(x - X_train), axis=1)


# ---------- Model evaluation ----------

def report(name, y_true, y_pred):
    """Print Accuracy, Precision and Recall as percentages."""
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred) * 100
    recall = recall_score(y_true, y_pred) * 100

    print(
        f"{name:<18} accuracy = {accuracy:5.1f}%   "
        f"precision = {precision:5.1f}%   "
        f"recall = {recall:5.1f}%"
    )


def agreement(pred_a, pred_b):
    """Proportion of samples where two models agree."""
    return np.mean(pred_a == pred_b)