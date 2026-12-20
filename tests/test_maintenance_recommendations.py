
from backend.explainability.maintenance_recommendations import (
    generate_maintenance_recommendations
)


def main():

    feature_names = [
        "num__Torque [Nm]",
        "num__Tool wear [min]",
        "num__Rotational speed [rpm]",
        "num__Air temperature [K]"
    ]

    shap_values = [
        5.21,
        1.05,
        0.93,
        -0.59
    ]

    recommendations = generate_maintenance_recommendations(
        shap_values=shap_values,
        feature_names=feature_names,
        top_n=3
    )

    print("\nMaintAI - Maintenance Recommendations")
    print("=" * 50)

    for recommendation in recommendations:

        print(f"\nFeature: {recommendation['feature']}")
        print(f"SHAP Contribution: {recommendation['shap_value']:.2f}")
        print(f"Reason: {recommendation['reason']}")
        print(f"Recommendation: {recommendation['recommendation']}")


if __name__ == "__main__":
    main()
