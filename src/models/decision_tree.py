import numpy as np

# ---------- Impurity measures ----------

def gini(y):
    """Gini impurity of class labels y: (n,). Returns a float."""
    p = np.bincount(y) / len(y)

    return 1 - np.sum(p ** 2)


def entropy(y):
    """Entropy (base 2) of class labels y: (n,). Returns a float."""
    p = np.bincount(y) / len(y)
    p = p[p > 0]  # avoid log2(0)

    return -np.sum(p * np.log2(p))

# ---------- Finding the best split ----------
    
def information_gain(y, y_left, y_right, impurity):
    """Impurity of y minus the weighted impurity of its two parts.

    impurity is any function that takes an array and returns a number
    (gini, entropy, or variance for regression).
    """
    n = len(y)
    weighted_impurity = (len(y_left) / n * impurity(y_left)
                         + len(y_right) / n * impurity(y_right))

    return impurity(y) - weighted_impurity


def best_split(X, y, impurity, rng=None, max_features=None):
    """Return (feature, threshold, gain) of the best split, or None if there is none.

    X: (n, d), y: (n,). If max_features is set, only that many randomly
    chosen features are considered (rng is required then). On equal gain
    the first split found wins.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    best = None
    best_gain = -np.inf
    
    if max_features is None:
        features = range(0, X.shape[1])
    else:
        features = rng.choice(X.shape[1], size=max_features, replace=False)
    
    for feature in features:
        values = np.unique(X[:, feature])
        thresholds = (values[:-1] + values[1:]) / 2

        for threshold in thresholds:
            mask = X[:, feature] < threshold
            gain = information_gain(y, y[mask], y[~mask], impurity)

            if gain > best_gain:
                best_gain = gain
                best = (feature, threshold, gain)

    return best

# ---------- Building the tree ----------

def majority_class(y):
    """Most frequent class in y: (n,) of non-negative integers. Ties go to the smaller label."""
    return np.argmax(np.bincount(y))


def make_leaf(y):
    """Leaf that predicts the majority class of y."""
    return {"leaf": True, "value": majority_class(y)}


def build_tree(X, y, depth, max_depth, min_samples_split, impurity, max_features=None, rng=None):
    """Recursively build a tree of nested dicts (leaf or split node)."""
    is_pure = len(np.unique(y)) == 1
    too_deep = depth >= max_depth
    too_small = len(y) < min_samples_split
    
    if is_pure or too_deep or too_small:
        return make_leaf(y)
    
    split = best_split(X, y, impurity, max_features=max_features, rng=rng)

    if split is None:
        return make_leaf(y)
    
    feature, threshold, gain = split

    if gain <= 0:
        return make_leaf(y)
    
    mask = X[:, feature] < threshold
    
    left = build_tree(X[mask], y[mask], depth + 1, max_depth, min_samples_split, impurity, max_features, rng)
    right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_samples_split, impurity, max_features, rng)
    
    return {
        "leaf": False,
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right
    }
    
# ---------- Prediction and printing ----------
    
def predict_one(node, x):
    """Walk the tree from node for one object x: (d,). Returns the value of the leaf reached."""
    if node["leaf"]:
        return node["value"]

    if x[node["feature"]] < node["threshold"]:
        return predict_one(node["left"], x)

    return predict_one(node["right"], x)


def _print_tree(node, depth=0):
    """Print the tree as nested if/else rules."""
    indent = "    " * depth

    if node["leaf"]:
        print(indent + f"class {node['value']}")
        return

    print(indent + f"if x[{node['feature']}] < {node['threshold']:.3f}:")
    _print_tree(node["left"], depth + 1)
    print(indent + "else:")
    _print_tree(node["right"], depth + 1)

# ---------- Classifier ----------

class DecisionTreeClassifier():
    """Decision tree for classification. criterion: "gini" or "entropy"."""
    
    criteria = {
        "gini": gini,
        "entropy": entropy
    }
    
    def __init__(self, max_depth=3, min_samples_split=2, criterion="gini", max_features=None, random_state=None):
        if criterion not in self.criteria:
            raise ValueError(
                f"Unsupported criterion: {criterion}. "
                f"Available criteria: {list(self.criteria)}"
            )

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.max_features = max_features
        self.random_state = random_state
        self.tree = None
        
    def fit(self, X, y):
        """Build the tree. X: (n, d), y: (n,). Returns self."""
        rng = np.random.default_rng(self.random_state)
        
        self.tree = build_tree(
            np.asarray(X), np.asarray(y),
            depth=0,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            impurity=self.criteria[self.criterion],
            max_features = self.max_features,
            rng=rng
        )
        
        return self
    
    def predict(self, X):
        """Predict classes for X: (m, d). Returns array of shape (m,)."""
        self._check_is_fitted()

        return np.array([predict_one(self.tree, x) for x in np.asarray(X)])
    
    def print_tree(self):
        self._check_is_fitted()
        _print_tree(self.tree)

    def _check_is_fitted(self):
        if self.tree is None:
            raise ValueError("Model is not fitted yet. Call fit() first.")