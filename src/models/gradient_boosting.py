import numpy as np

from src.models.regression_tree import RegressionTree


class GradientBoostingRegressor:
    """Gradient boosting for regression with squared error.

    Starts from the mean of y, then repeatedly fits a small regression
    tree to the current residuals and adds its scaled predictions.

    Parameters:
        n_estimators: number of trees.
        learning_rate: shrinkage applied to each tree's contribution.
        max_depth: depth of each (weak) tree.

    Attributes (after fit):
        f0: initial prediction, the mean of y.
        trees: list of fitted regression trees, length n_estimators.
    """
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        
        self.trees = None
        self.f0 = None
        
    def fit(self, X, y):
        """Fit trees to residuals one by one. X: (n, d), y: (n,). Returns self."""
        X = np.asarray(X)
        y = np.asarray(y)
        
        f0 = np.mean(y)
        F = np.full_like(y, f0, dtype=float)
        
        trees = []
        
        for _ in range(self.n_estimators):
            residuals = y - F
            
            regression_tree = RegressionTree(max_depth=self.max_depth)
            regression_tree.fit(X, residuals)
            
            F = F + self.learning_rate * regression_tree.predict(X)
            
            trees.append(regression_tree)
            
        self.trees = trees
        self.f0 = f0
        
        return self
    
    def predict(self, X):
        """Predict f0 plus the scaled sum of all trees. X: (m, d). Returns array of shape (m,)."""
        self._check_is_fitted()
        
        predictions = np.full(len(X), self.f0)
        
        for tree in self.trees:
            prediction = tree.predict(X) * self.learning_rate
            predictions += prediction
            
        return predictions
        
    def _check_is_fitted(self):
        if self.trees is None:
            raise ValueError("Model is not fitted yet. Call fit() first.")