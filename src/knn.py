import numpy as np
from src.metrics import euclidean_distances, manhattan_distances


class KNNClassifier:
    def __init__(self, k=3, metric="euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        self.X = X
        self.y = y
        
        return self

    def predict(self, X):
        result = []
        
        for line in X:
            if self.metric == "euclidean":
                dists = euclidean_distances(line, self.X)
            elif self.metric == "manhattan":
                dists = manhattan_distances(line, self.X)
            else:
                raise ValueError("This metric is not supported or there is an error in the name")
            nearest_k = np.argsort(dists)[:self.k]
        
            result.append(np.argmax(np.bincount(self.y[nearest_k])))
        
        return np.array(result)