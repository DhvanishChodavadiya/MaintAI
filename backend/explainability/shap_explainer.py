
def generate_shap_text_explanation(
    shap_values,
    feature_names,
    top_n=3,
):
    """
    Convert SHAP values into a human-readable explanation.

    Positive SHAP values increase the model output.
    Negative SHAP values decrease the model output.

    Note: For our XGBoost model, these contributions
    are measured in raw log-odds, not probabilities.
    """

    feature_contributions = []

    for feature_name, shap_value in zip(
        feature_names,
        shap_values,
    ):
        # Make transformed feature names easier to read.
        readable_name = feature_name.replace(
            "num__", ""
        ).replace(
            "cat__", ""
        )

        feature_contributions.append({
            "feature": readable_name,
            "contribution": float(shap_value),
        })

    # Sort features by their contribution.
    positive_features = sorted(
        [
            item for item in feature_contributions
            if item["contribution"] > 0
        ],
        key=lambda item: item["contribution"],
        reverse=True,
    )

    negative_features = sorted(
        [
            item for item in feature_contributions
            if item["contribution"] < 0
        ],
        key=lambda item: item["contribution"],
    )

    # Select the strongest contributors.
    top_positive = positive_features[:top_n]
    top_negative = negative_features[:top_n]

    explanation_parts = []

    if top_positive:
        increasing_factors = ", ".join(
            (
                f"{item['feature']} "
                f"(+{item['contribution']:.2f})"
            )
            for item in top_positive
        )

        explanation_parts.append(
            "The following features increased the "
            f"model's failure score: {increasing_factors}."
        )

    if top_negative:
        decreasing_factors = ", ".join(
            (
                f"{item['feature']} "
                f"({item['contribution']:.2f})"
            )
            for item in top_negative
        )

        explanation_parts.append(
            "The following features decreased the "
            f"model's failure score: {decreasing_factors}."
        )

    if not explanation_parts:
        return "No meaningful feature contributions were found."

    return " ".join(explanation_parts)
