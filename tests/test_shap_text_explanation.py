
from backend.explainability.shap_explainer import (
    generate_shap_text_explanation,
)


def main():
    # Example SHAP values from our individual machine.
    shap_values = [
        -0.59,  # Air temperature
        0.59,   # Process temperature
        0.90,   # Rotational speed
        5.21,   # Torque
        1.05,   # Tool wear
        0.23,   # Type L
        0.11,   # Type M
        0.02,   # Type H
    ]

    feature_names = [
        "num__Air temperature [K]",
        "num__Process temperature [K]",
        "num__Rotational speed [rpm]",
        "num__Torque [Nm]",
        "num__Tool wear [min]",
        "cat__Type_L",
        "cat__Type_M",
        "cat__Type_H",
    ]

    explanation = generate_shap_text_explanation(
        shap_values=shap_values,
        feature_names=feature_names,
        top_n=3,
    )

    print("\nMaintAI - Human-readable Explanation")
    print("=" * 55)
    print(explanation)


if __name__ == "__main__":
    main()
