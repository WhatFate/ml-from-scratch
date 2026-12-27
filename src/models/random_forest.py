import numpy as np
from src.models.decision_tree import DecisionTreeClassifier, majority_class
from src.models.bagging import bootstrap_sample

class RandomForestClassifier:
    """Random forest for classification: bagging of decision trees with
    a random subset of features considered at every split.

    Class labels must be non-negative integers (0, 1, ...).

    Parameters:
        n_estimators: number of trees in the forest.
        max_depth: maximum depth of each tree.
        max_features: number of features each split may consider.
            "sqrt" uses max(1, int(sqrt(n_features))), None uses all
            features (plain bagging), an int is capped at n_features.
        random_state: seed for reproducibility (None for a random seed).

    Attributes (after fit):
        trees: list of fitted decision trees, length n_estimators.
        bootstrap_indices: list of arrays, indices of the bootstrap sample
            each tree was trained on (used for the OOB score).
        oob_predictions: set by oob_score(); out-of-bag prediction for each
            object, -1 if no tree left that object out of its sample.
    """
    
    def __init__(self, n_estimators=25, max_depth=10, max_features="sqrt", random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        
        self.trees = None

    def fit(self, X, y):
        """Train the forest on bootstrap samples. X: (n, d), y: (n,). Returns self."""
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.rng = np.random.default_rng(self.random_state)
        
        d = X.shape[1]
        
        if self.max_features == "sqrt":    
            m = max(1, int(np.sqrt(d)))
        elif self.max_features is None:
            m = d
        else:
            m = self.max_features
        
        m = min(m, d)
        
        trees = []
        bootstrap_indices = []
        
        for _ in range(self.n_estimators):
            X_b, y_b, idx = bootstrap_sample(X, y, self.rng)
            seed = int(self.rng.integers(0, 2**31))
            
            tree = DecisionTreeClassifier(max_depth=self.max_depth, max_features=m, random_state=seed).fit(X_b, y_b)
            
            trees.append(tree)
            bootstrap_indices.append(idx)
        
        self.trees = trees
        self.bootstrap_indices = bootstrap_indices
        
        return self
    
    def predict(self, X):
        """Predict classes by majority vote of the trees. X: (m, d). Returns array of shape (m,).

        On a tie the smaller class label wins.
        """
        self._check_is_fitted()
        
        all_predictions = []
        
        for tree in self.trees:
            all_predictions.append(tree.predict(X))

        return np.apply_along_axis(majority_class, 0, np.array(all_predictions))
    
    def oob_score(self, X, y):
        """Out-of-bag accuracy. X: (n, d), y: (n,). Returns a float.

        X, y must be the same data the forest was trained on, otherwise the
        stored bootstrap indices do not match the objects. Each object is
        predicted only by the trees that did not see it; objects seen by
        every tree are skipped. On a tie the smaller class label wins,
        the same rule as in predict().
        """
        self._check_is_fitted()
        
        X = np.asarray(X)
        y = np.asarray(y)
        
        n = len(X)
        
        votes = np.full((self.n_estimators, n), -1)
        
        for t in range(self.n_estimators):
            oob_idx = np.setdiff1d(np.arange(n), self.bootstrap_indices[t])
            
            if len(oob_idx) > 0:
                votes[t, oob_idx] = self.trees[t].predict(X[oob_idx])
                
        self.oob_predictions = np.full(n, -1)

        for i in range(n):
            object_votes = votes[:, i]
            object_votes = object_votes[object_votes != -1]

            if len(object_votes) == 0:
                continue
            
            self.oob_predictions[i] = majority_class(object_votes)
                
        mask = self.oob_predictions != -1
            
        prediction = self.oob_predictions[mask] == y[mask]
            
        return np.mean(prediction)
    
    def _check_is_fitted(self):
        if self.trees is None:
            raise ValueError("Model is not fitted yet. Call fit() first.")