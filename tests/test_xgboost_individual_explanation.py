
from pathlib import Path

import matplotlib.pyplot as plt
import shap

from backend.data.validation import load_dataset
from backend.data.preprocessing import prepare_features_and_target
from backend.data.splitting import split_train_validation_test
from backend.models.tree_models import create_xgboost_model

from backend.explainability.shap_explainer import (
    generate_shap_text_explanation,
)
from backend.explainability.maintenance_recommendations import (
    generate_maintenance_recommendations,
)


FAILURE_THRESHOLD = 0.12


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

    print("\nMaintAI - Individual Machine Explanation")
    print("=" * 60)

    # Train our selected XGBoost model.
    model = create_xgboost_model(scale_pos_weight=1)
    model.fit(X_train, y_train)

    # Get the fitted preprocessing and classifier steps.
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Transform validation data.
    X_validation_transformed = preprocessor.transform(
        X_validation
    )

    feature_names = preprocessor.get_feature_names_out()

    # Predict failure probabilities.
    probabilities = model.predict_proba(X_validation)[:, 1]

    # Find the machine with the highest predicted failure risk.
    machine_index = probabilities.argmax()

    machine_probability = probabilities[machine_index]
    actual_failure = int(y_validation.iloc[machine_index])

    machine_prediction = int(
        machine_probability >= FAILURE_THRESHOLD
    )

    # Display original sensor readings.
    machine_data = X_validation.iloc[machine_index]

    print("\nSelected Machine Sensor Readings")
    print("-" * 60)

    for feature_name, feature_value in machine_data.items():
        print(f"{feature_name}: {feature_value}")

    print("\nPrediction Results")
    print("-" * 60)
    print(f"Predicted failure probability: {machine_probability:.4f}")
    print(f"Failure threshold: {FAILURE_THRESHOLD:.2f}")
    print(f"Actual failure label: {actual_failure}")
    print(f"Predicted failure label: {machine_prediction}")

    if machine_prediction == 1:
        print("Prediction: MACHINE FAILURE RISK DETECTED")
    else:
        print("Prediction: NO FAILURE FLAG AT CURRENT THRESHOLD")

    # Calculate SHAP values for validation observations.
    print("\nCalculating individual SHAP explanation...")

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer(
        X_validation_transformed
    )

    # Extract the selected machine's SHAP values.
    machine_shap_values = shap_values[machine_index]

    # Generate a human-readable explanation.
    text_explanation = generate_shap_text_explanation(
        shap_values=machine_shap_values.values,
        feature_names=feature_names,
        top_n=3,
    )

    print("\nHuman-readable Machine Explanation")
    print("-" * 60)
    print(text_explanation)

        # Generate maintenance recommendations.
    recommendations = generate_maintenance_recommendations(
        shap_values=machine_shap_values.values,
        feature_names=feature_names,
        top_n=3,
    )

    print("\nMaintenance Recommendations")
    print("-" * 60)

    for recommendation in recommendations:

        if "message" in recommendation:
            print(recommendation["message"])
            continue

        print(f"\nFeature: {recommendation['feature']}")
        print(
            f"SHAP Contribution: "
            f"{recommendation['shap_value']:.2f}"
        )
        print(f"Reason: {recommendation['reason']}")
        print(
            f"Recommended Action: "
            f"{recommendation['recommendation']}"
        )

    # Add original transformed feature names to the explanation.
    individual_explanation = shap.Explanation(
        values=machine_shap_values.values,
        base_values=machine_shap_values.base_values,
        data=machine_shap_values.data,
        feature_names=feature_names,
    )

    print("Individual SHAP explanation calculated!")

    # Generate the waterfall plot.
    plt.figure(figsize=(10, 7))

    shap.plots.waterfall(
        individual_explanation,
        max_display=8,
        show=False,
    )

    plt.title("MaintAI - Individual Machine Failure Explanation")
    plt.tight_layout()

    # Save the plot.
    output_directory = Path("docs/figures")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_directory / "xgboost_individual_explanation.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"\nIndividual explanation saved to: {output_path}")


if __name__ == "__main__":
    main()
