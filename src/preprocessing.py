def minmax_scale(X_train, X_test):
    X_min = X_train.min(axis=0)
    X_max = X_train.max(axis=0)
    
    X_train_scaled = (X_train - X_min) / (X_max - X_min)
    X_test_scaled = (X_test - X_min) / (X_max - X_min)
    
    return X_train_scaled, X_test_scaled