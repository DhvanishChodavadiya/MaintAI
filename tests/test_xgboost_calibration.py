
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

from backend.data.validation import load_dataset
from backend.data.preprocessing import prepare_features_and_target
from backend.data.splitting import split_train_validation_test
from backend.models.tree_models import create_xgboost_model


def main():
    # Load and split the dataset.
    df = load_dataset()
    X, y = prepare_features_and_target(df)

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    ) = split_train_validation_test(X, y)

    print("\nXGBoost Probability Calibration")
    print("-" * 60)

    # Train our selected XGBoost configuration.
    model = create_xgboost_model(scale_pos_weight=1)
    model.fit(X_train, y_train)

    # Generate failure probabilities on validation data.
    probabilities = model.predict_proba(X_validation)[:, 1]

    # Calculate calibration metrics.
    brier_score = brier_score_loss(
        y_validation,
        probabilities
    )

    cross_entropy_loss = log_loss(
        y_validation,
        probabilities
    )

    baseline_probability = np.full(
        len(y_validation),
        y_validation.mean()
    )

    baseline_brier_score = brier_score_loss(
        y_validation,
        baseline_probability
    )

    print(f"Actual failure rate: {y_validation.mean():.4f}")
    print(f"Mean predicted probability: {probabilities.mean():.4f}")
    print(f"Brier score: {brier_score:.4f}")
    print(f"Baseline Brier score: {baseline_brier_score:.4f}")
    print(f"Log loss: {cross_entropy_loss:.4f}")

    # Calculate values for the reliability diagram.
    actual_rates, predicted_rates = calibration_curve(
        y_validation,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    # Create the calibration plot.
    plt.figure(figsize=(8, 6))

    plt.plot(
        predicted_rates,
        actual_rates,
        marker="o",
        label="XGBoost"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel("Mean predicted failure probability")
    plt.ylabel("Actual failure frequency")
    plt.title("XGBoost Calibration Curve")
    plt.legend()
    plt.grid(True)

    # Save the figure.
    output_directory = Path("docs/figures")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "xgboost_calibration_curve.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nCalibration plot saved to: {output_path}")


if __name__ == "__main__":
    main()
