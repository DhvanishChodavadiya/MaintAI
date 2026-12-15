
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.calibration import (
    CalibratedClassifierCV,
    calibration_curve,
)
from sklearn.metrics import brier_score_loss, log_loss

from backend.data.validation import load_dataset
from backend.data.preprocessing import prepare_features_and_target
from backend.data.splitting import split_train_validation_test
from backend.models.tree_models import create_xgboost_model


def evaluate_model(name, model, X_validation, y_validation):
    probabilities = model.predict_proba(X_validation)[:, 1]

    brier = brier_score_loss(y_validation, probabilities)
    loss = log_loss(y_validation, probabilities)

    print(f"\n{name}")
    print("-" * 45)
    print(f"Brier score: {brier:.5f}")
    print(f"Log loss: {loss:.5f}")

    return probabilities


def main():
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

    print("\nXGBoost Calibration Comparison")
    print("=" * 55)

    # Original XGBoost model.
    original_model = create_xgboost_model(scale_pos_weight=1)
    original_model.fit(X_train, y_train)

    original_probabilities = evaluate_model(
        "Original XGBoost",
        original_model,
        X_validation,
        y_validation,
    )

    # Platt scaling.
    sigmoid_model = CalibratedClassifierCV(
        estimator=create_xgboost_model(scale_pos_weight=1),
        method="sigmoid",
        cv=5,
    )

    sigmoid_model.fit(X_train, y_train)

    sigmoid_probabilities = evaluate_model(
        "XGBoost + Platt Scaling",
        sigmoid_model,
        X_validation,
        y_validation,
    )

    # Isotonic regression.
    isotonic_model = CalibratedClassifierCV(
        estimator=create_xgboost_model(scale_pos_weight=1),
        method="isotonic",
        cv=5,
    )

    isotonic_model.fit(X_train, y_train)

    isotonic_probabilities = evaluate_model(
        "XGBoost + Isotonic Regression",
        isotonic_model,
        X_validation,
        y_validation,
    )

    # Compare calibration curves.
    plt.figure(figsize=(9, 7))

    model_probabilities = {
        "Original XGBoost": original_probabilities,
        "Platt Scaling": sigmoid_probabilities,
        "Isotonic Regression": isotonic_probabilities,
    }

    for name, probabilities in model_probabilities.items():
        actual_rates, predicted_rates = calibration_curve(
            y_validation,
            probabilities,
            n_bins=5,
            strategy="quantile",
        )

        plt.plot(
            predicted_rates,
            actual_rates,
            marker="o",
            label=name,
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.xlabel("Mean predicted failure probability")
    plt.ylabel("Actual failure frequency")
    plt.title("XGBoost Calibration Method Comparison")
    plt.legend()
    plt.grid(True)

    output_directory = Path("docs/figures")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_directory / "xgboost_calibration_comparison.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nComparison plot saved to: {output_path}")


if __name__ == "__main__":
    main()
