import numpy as np
from src.models.decision_tree import DecisionTreeClassifier as MyDecisionTree
from src.models.decision_tree import majority_class

def bootstrap_sample(X, y, rng):
    """Draw a bootstrap sample (n objects with replacement) from X, y.

    X: (n, d), y: (n,), rng: numpy Generator.
    Returns X_b, y_b and idx, the array of chosen row indices (shape (n,)).
    """
    X = np.asarray(X)
    y = np.asarray(y)
    
    idx = rng.choice(len(X), size=len(X), replace=True)

    X_b = X[idx]
    y_b = y[idx]

    return X_b, y_b, idx

class BaggingClassifier:
    """Bagging of decision trees: each tree is trained on its own bootstrap
    sample, predictions are combined by majority vote.

    Class labels must be non-negative integers (0, 1, ...).

    Parameters:
        n_estimators: number of trees.
        max_depth: maximum depth of each tree.
        random_state: seed for reproducibility (None for a random seed).

    Attributes (after fit):
        trees: list of fitted decision trees, length n_estimators.
    """
    
    def __init__(self, n_estimators=25, max_depth=10, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        
        self.trees = None
                
    def fit(self, X, y):
        """Train n_estimators trees on bootstrap samples. X: (n, d), y: (n,). Returns self."""
        trees = []
        
        self.rng = np.random.default_rng(self.random_state)
        
        for _ in range(self.n_estimators):
            tree = MyDecisionTree(max_depth=self.max_depth)
            
            X_b, y_b, _ = bootstrap_sample(X, y, self.rng)
            
            trees.append(tree.fit(X_b, y_b))
        
        self.trees = trees
        
        return self
    
    def predict(self, X):
        """Predict classes by majority vote. X: (m, d). Returns array of shape (m,).

        On a tie the smaller class label wins.
        """
        self._check_is_fitted()
        
        all_predictions = []
        
        for tree in self.trees:
            all_predictions.append(tree.predict(X))

        return np.apply_along_axis(majority_class, 0, np.array(all_predictions))
    
    def _check_is_fitted(self):
        if self.trees is None:
            raise ValueError("Model is not fitted yet. Call fit() first.")