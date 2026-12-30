import numpy as np

def make_blobs(centers, n_per_cluster, std, seed):
    """Gaussian clusters. Returns X: (len(centers) * n_per_cluster, d) and true labels."""
    rng = np.random.default_rng(seed)
    
    clusters = [
        rng.normal(loc=center, scale=std, size=(n_per_cluster, len(center)))
        for center in centers
    ]
    
    X = np.vstack(clusters)
    true_clusters = np.repeat(np.arange(len(centers)), n_per_cluster)
     
    return X, true_clusters