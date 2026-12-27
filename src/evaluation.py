import numpy as np
from src.metrics import mean_squared_error


def mse_curves(model, X_train, y_train, X_val, y_val):
    """Train and validation MSE after 0, 1, ..., n_estimators trees of a fitted boosting model.

    Uses model.f0, model.trees and model.learning_rate.
    Returns two lists of length n_estimators + 1.
    """
    
    train_pred = np.full(len(X_train), model.f0)
    val_pred = np.full(len(X_val), model.f0)

    train_mse = []
    val_mse = []

    train_mse.append(mean_squared_error(y_train, train_pred))
    val_mse.append(mean_squared_error(y_val, val_pred))

    for tree in model.trees:
        train_pred = train_pred + model.learning_rate * tree.predict(X_train)
        val_pred = val_pred + model.learning_rate * tree.predict(X_val)
        
        train_mse.append(mean_squared_error(y_train, train_pred))
        val_mse.append(mean_squared_error(y_val, val_pred))
        
    return train_mse, val_mse