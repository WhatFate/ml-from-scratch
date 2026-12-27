import numpy as np
from src.models.decision_tree import best_split, predict_one

# ---------- Impurity measure ----------

def variance(y):
    """Mean squared deviation from the mean. y: (n,). Returns a float."""
    y = np.asarray(y)
    
    return np.mean((y - np.mean(y)) ** 2)

# ---------- Building the tree ----------

def make_leaf(y):
    """Leaf that predicts the mean of y. y: (n,)."""
    return {"leaf": True, "value": np.mean(y)}


def build_tree(X, y, depth, max_depth, min_samples_split):
    """Recursively build a regression tree of nested dicts (leaf or split node)."""
    is_pure = np.isclose(variance(y), 0)
    too_deep = depth >= max_depth
    too_small = len(y) < min_samples_split
    
    if is_pure or too_deep or too_small:
        return make_leaf(y)
    
    split = best_split(X, y, variance)

    if split is None:
        return make_leaf(y)
    
    feature, threshold, gain = split

    if gain <= 0:
        return make_leaf(y)
    
    mask = X[:, feature] < threshold
    
    left = build_tree(X[mask], y[mask], depth + 1, max_depth, min_samples_split)
    right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_samples_split)
    
    return {
        "leaf": False,
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right
    }
    
# ---------- Regressor ----------

class RegressionTree:
    """Decision tree for regression: splits reduce variance, leaves predict the mean."""

    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        
        self.tree = None
        
    def fit(self, X, y):
        """Build the tree. X: (n, d), y: (n,) of numbers. Returns self."""
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.tree = build_tree(X, y, depth=0, max_depth=self.max_depth, min_samples_split=self.min_samples_split)
        
        return self
    
    def predict(self, X):
        """Predict values for X: (m, d). Returns array of shape (m,)."""
        self._check_is_fitted()
        
        return np.array([predict_one(self.tree, x) for x in np.asarray(X)])
    
    def _check_is_fitted(self):
        if self.tree is None:
            raise ValueError("Model is not fitted yet. Call fit() first.")