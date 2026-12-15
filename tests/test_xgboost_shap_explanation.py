
from pathlib import Path

import matplotlib.pyplot as plt
import shap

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

    print("\nMaintAI - SHAP Explainability")
    print("=" * 55)

    # Train our selected XGBoost model.
    model = create_xgboost_model(scale_pos_weight=1)
    model.fit(X_train, y_train)

    # Access the fitted preprocessing and XGBoost steps.
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Transform validation data using the fitted preprocessor.
    X_validation_transformed = preprocessor.transform(
        X_validation
    )

    feature_names = preprocessor.get_feature_names_out()

    print(f"\nNumber of transformed features: {len(feature_names)}")
    print("Calculating SHAP values...")

    # Explain the trained XGBoost model.
    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer(
        X_validation_transformed
    )

    print("SHAP values calculated successfully!")

    # Generate the global SHAP summary plot.
    plt.figure(figsize=(10, 7))

    shap.summary_plot(
        shap_values.values,
        X_validation_transformed,
        feature_names=feature_names,
        show=False,
    )

    plt.title("MaintAI - SHAP Feature Impact")
    plt.tight_layout()

    # Save the plot.
    output_directory = Path("docs/figures")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_directory / "xgboost_shap_summary.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"\nSHAP summary saved to: {output_path}")

    # Display mean absolute SHAP importance.
    mean_absolute_shap = abs(
        shap_values.values
    ).mean(axis=0)

    print("\nGlobal SHAP Feature Importance")
    print("-" * 55)

    for name, importance in sorted(
        zip(feature_names, mean_absolute_shap),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"{name}: {importance:.5f}")


if __name__ == "__main__":
    main()
