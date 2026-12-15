
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.inspection import permutation_importance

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

    print("\nXGBoost Feature Importance")
    print("=" * 55)

    # Train our selected model.
    model = create_xgboost_model(scale_pos_weight=1)
    model.fit(X_train, y_train)

    # Calculate permutation importance on validation data.
    importance_results = permutation_importance(
        model,
        X_validation,
        y_validation,
        scoring="average_precision",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    # Organize the results.
    importance_table = pd.DataFrame({
        "feature": X_validation.columns,
        "importance_mean": importance_results.importances_mean,
        "importance_std": importance_results.importances_std,
    })

    importance_table = importance_table.sort_values(
        by="importance_mean",
        ascending=False,
    )

    print("\nFeature Importance Results")
    print("-" * 55)
    print(importance_table.to_string(index=False))

    # Plot the feature importance.
    plt.figure(figsize=(10, 6))

    plt.barh(
        importance_table["feature"],
        importance_table["importance_mean"],
        xerr=importance_table["importance_std"],
    )

    plt.xlabel("Decrease in Average Precision")
    plt.ylabel("Input Features")
    plt.title("XGBoost Permutation Feature Importance")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    # Save the figure.
    output_directory = Path("docs/figures")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_directory / "xgboost_feature_importance.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nFeature importance plot saved to: {output_path}")


if __name__ == "__main__":
    main()
