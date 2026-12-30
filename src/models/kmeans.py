import numbers

import numpy as np

# ---------- Cluster assignment and update ----------

def assign_clusters(X, centroids):
    """Index of the nearest centroid for every object. X: (n, d), centroids: (k, d). Returns array of shape (n,)."""
    squared_distances = []
    
    for point in X:
        squared_distances.append(np.sum((point - centroids) ** 2, axis=1))
        
    return np.argmin(np.array(squared_distances), axis=1)

def update_centroids(X, labels, n_clusters, old_centroids):
    """Move every centroid to the mean of its cluster. Returns array of shape (k, d).

    An empty cluster keeps its old centroid.
    """
    new_centroids = []
    
    for cluster_id in range(n_clusters):
        members = X[labels == cluster_id]
        if len(members) == 0:
            new_centroids.append(old_centroids[cluster_id])
        else:
            new_centroids.append(np.mean(members, axis=0))

    return np.array(new_centroids)

def init_kmeanspp(X, n_clusters, rng):
    """Choose initial centroids with k-means++. X: (n, d). Returns array of shape (n_clusters, d).

    The first centroid is a random object. Every next one is drawn with
    probability proportional to the squared distance to the nearest
    centroid chosen so far, so new centroids tend to start far from old ones.
    """
    first_index = rng.choice(len(X))
    centroids = X[[first_index]]
    
    for _ in range(n_clusters - 1):
        nearest_sq_dist = np.array([
            np.min(np.sum((point - centroids) ** 2, axis=1))
            for point in X
        ])

        if np.sum(nearest_sq_dist) == 0:
            centroids = np.vstack([centroids, np.repeat(centroids[[0]], n_clusters - len(centroids), axis=0)])
            break

        probabilities = nearest_sq_dist / np.sum(nearest_sq_dist)
        
        next_index = rng.choice(len(X), p=probabilities)
        centroids = np.vstack([centroids, X[next_index]])
        
    return centroids

# ---------- Clustering ----------
    
class KMeans:
    """K-Means clustering with Lloyd's algorithm and multiple initializations.

    Each run starts with centroids selected using the specified initialization
    method, then alternates between assigning every object to its nearest
    centroid and moving each centroid to the mean of its cluster, until the
    centroids stop moving. The algorithm is run n_init times and the run with
    the lowest inertia is kept, because a single run can get stuck in a poor
    solution.

    Parameters:
        n_clusters: number of clusters.
        max_iter: maximum number of assign/update iterations in one run.
        n_init: number of restarts; the run with the lowest inertia is kept.
        tol: stop a run when no centroid moves by more than this distance.
        init: how initial centroids are chosen. "random" takes random objects,
            "k-means++" draws every next centroid with probability proportional
            to the squared distance to the nearest centroid chosen so far.
        random_state: seed for the choice of initial centroids.

    Attributes (after fit):
        centroids: cluster centers of the best run, shape (n_clusters, d).
        labels: cluster index of every training object, shape (n,).
        inertia: sum of squared distances from objects to their centroids.
    """
    
    def __init__(self, n_clusters=2, max_iter=100, n_init=10, tol=1e-4, init="k-means++", random_state=0):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.tol = tol
        self.init = init
        self.random_state = random_state
        
        self._validate_parameters()

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None
        
    def fit(self, X):
        """Run Lloyd's algorithm n_init times and keep the run with the lowest inertia.

        X: (n, d). Returns self.
        """
        X = np.asarray(X)
        
        rng = np.random.default_rng(self.random_state)
        
        best_centroids = None
        best_labels = None
        best_inertia = np.inf
        
        for _ in range(self.n_init):
            centroids, labels, inertia = self._run_once(X, rng)
            
            if inertia < best_inertia:
                best_centroids = centroids
                best_labels = labels
                best_inertia = inertia
        
        self.centroids_ = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia

        return self
    
    def predict(self, X):
        """Index of the nearest centroid for every object. X: (m, d). Returns array of shape (m,)."""
        self._check_is_fitted()

        return assign_clusters(np.asarray(X), self.centroids_)
    
    def _run_once(self, X, rng):
        """One run of Lloyd's algorithm using the selected initialization method.

        Returns centroids (k, d), labels (n,) and inertia of this run.
        """
        if self.init == "k-means++":
            centroids = init_kmeanspp(X, self.n_clusters, rng)
        else:
            initial_indices = rng.choice(len(X), size=self.n_clusters, replace=False)
            centroids = X[initial_indices]
        
        for _ in range(self.max_iter):
            previous_centroids = centroids.copy()
            
            labels = assign_clusters(X, centroids)
            centroids = update_centroids(X, labels, self.n_clusters, previous_centroids)
            
            max_shift = np.max(np.linalg.norm(centroids - previous_centroids, axis=1))
            
            if max_shift < self.tol:
                break
        
        labels = assign_clusters(X, centroids)

        own_centroids = centroids[labels]
        inertia = np.sum((X - own_centroids) ** 2)
        
        return (centroids, labels, inertia)
        
    def _check_is_fitted(self):
        if self.centroids is None:
            raise ValueError("Model is not fitted yet. Call fit() first.")
        
    def _validate_parameters(self):
        if not _is_positive_int(self.n_clusters):
            raise ValueError("n_clusters must be a positive integer.")

        if not _is_positive_int(self.max_iter):
            raise ValueError("max_iter must be a positive integer.")

        if not _is_positive_int(self.n_init):
            raise ValueError("n_init must be a positive integer.")

        if (
            not isinstance(self.tol, numbers.Real)
            or isinstance(self.tol, bool)
            or not np.isfinite(self.tol)
            or self.tol < 0
        ):
            raise ValueError("tol must be a finite non-negative number.")

        if self.init not in ("random", "k-means++"):
            raise ValueError("init must be either 'random' or 'k-means++'.")


def _is_positive_int(value):
    """True for a positive integer, including NumPy integers (np.int64), but not bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 1