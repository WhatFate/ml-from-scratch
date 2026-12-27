import numpy as np
import matplotlib.pyplot as plt
from src.metrics import accuracy_score


def plot_predictions(y_true, y_pred, title):
    """Scatter of predictions vs. true values with the ideal diagonal.

    y_true, y_pred: arrays of shape (n,). Points on the red line are perfect predictions.
    """
    plt.scatter(y_true, y_pred, alpha=0.5)
    limits = [y_true.min(), y_true.max()]
    plt.plot(limits, limits, color="red")
    
    plt.xlabel("true y")
    plt.ylabel("predicted y")
    plt.title(title)
    
    plt.show()


def plot_accuracy_by_n_estimators(
    X_val, y_val,
    my_train_accuracies, sk_train_accuracies, 
    my_val_accuracies, sk_val_accuracies,
    baseline,
    n_estimators_arr, 
    title
):
    """Plot train and validation accuracy of my model and scikit-learn against the number of trees.

    Each accuracy argument is a list with one value per entry of n_estimators_arr.
    The gray line is the accuracy of the fitted baseline on (X_val, y_val).
    """
    
    plt.figure(figsize=(10, 5))

    plt.plot(n_estimators_arr, my_train_accuracies, marker="o", label="Mine (Train)")
    plt.plot(n_estimators_arr, sk_train_accuracies, marker="o", linestyle="--", label="Sklearn (Train)")
    plt.plot(n_estimators_arr, my_val_accuracies, marker="o", label="Mine (Validation)")
    plt.plot(n_estimators_arr, sk_val_accuracies, marker="o", linestyle="--", label="Sklearn (Validation)")

    plt.axhline(accuracy_score(y_val, baseline.predict(X_val)), color="gray", linestyle=":", label="Baseline")

    plt.title(title)
    plt.xlabel("n_estimators")
    plt.ylabel("accuracy")

    plt.xticks(n_estimators_arr)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()
    

def plot_mse_by_n_estimators(
    model_train_mse, 
    model_val_mse,
    baseline_mse,
    noise_mse,
    n_estimators,
    title="Gradient Boosting: Learning Curve"
):
    """Plot train and validation MSE against the number of trees.

    Draws the baseline and noise levels as horizontal lines and marks the
    validation minimum. n_estimators: array of x values, e.g. np.arange(301).
    """
    
    fig, ax = plt.subplots(figsize=(13, 7))

    ax.plot(
        n_estimators,
        model_train_mse,
        label="Train",
        linestyle="--",
        alpha=0.7,
        linewidth=2
    )

    ax.plot(n_estimators, model_val_mse, label="Validation", linewidth=2.2)

    ax.axhline(
        baseline_mse,
        color="gray",
        linestyle=":",
        linewidth=2,
        label=f"Baseline ({baseline_mse:.3f})"
    )
    
    ax.axhline(
        noise_mse,
        color="black",
        linestyle=":",
        linewidth=2,
        label=f"Noise MSE ({noise_mse:.3f})"
    )

    best_idx = np.argmin(model_val_mse)
    best_mse = model_val_mse[best_idx]
    best_estimators = n_estimators[best_idx]

    ax.scatter(
        best_estimators,
        best_mse,
        color="red",
        edgecolors="black",
        s=65,
        zorder=5,
        label=f"Best MSE ({best_mse:.3f})"
    )

    ax.annotate(
        f"{best_mse:.3f}\n{best_estimators} trees",
        (best_estimators, best_mse),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9
    )

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel("Number of Estimators")
    ax.set_ylabel("Mean Squared Error (MSE)")

    ax.legend(fontsize=9, loc="best")
    ax.grid(alpha=0.25)
    ax.set_xlim(0, max(n_estimators))

    plt.tight_layout()
    plt.show()


def plot_mse_by_parameter(
    models_train_mse, 
    models_val_mse,
    baseline_mse,
    noise_mse,
    n_estimators, 
    param_name,
    title=None
):
    """Plot MSE curves for several parameter values on one figure.

    models_train_mse, models_val_mse: dicts {parameter value: list of MSE},
    as returned by mse_curves for each model. param_name is used in labels.
    Marks the validation minimum of every curve.
    """
    
    fig, ax = plt.subplots(figsize=(13, 7))

    colors = plt.cm.viridis(
        np.linspace(0, 0.9, len(models_train_mse))
    )

    for (param_value, train_mse), (_, val_mse), color in zip(
        models_train_mse.items(),
        models_val_mse.items(),
        colors
    ):
        ax.plot(
            n_estimators,
            train_mse,
            color=color,
            linestyle="--",
            alpha=0.65,
            linewidth=1.8,
            label=f"Train ({param_name}={param_value})"
        )

        ax.plot(
            n_estimators,
            val_mse,
            color=color,
            linewidth=2.2,
            label=f"Validation ({param_name}={param_value})"
        )

        best_idx = np.argmin(val_mse)
        best_mse = val_mse[best_idx]
        best_estimators = n_estimators[best_idx]

        ax.scatter(
            best_estimators,
            best_mse,
            color=color,
            edgecolors="black",
            s=65,
            zorder=5
        )

        ax.annotate(
            f"{best_mse:.3f}\n{best_estimators} trees",
            (best_estimators, best_mse),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=8
        )

    ax.axhline(
        baseline_mse,
        color="gray",
        linestyle=":",
        linewidth=2,
        label=f"Baseline ({baseline_mse:.3f})"
    )
    
    ax.axhline(
        noise_mse,
        color="black",
        linestyle=":",
        linewidth=2,
        label=f"Noise MSE ({noise_mse:.3f})"
    )
    
    if title is None:
        title = f"Gradient Boosting: {param_name} Comparison"

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel("Number of Estimators")
    ax.set_ylabel("Mean Squared Error (MSE)")

    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, max(n_estimators))

    plt.tight_layout()
    plt.show()