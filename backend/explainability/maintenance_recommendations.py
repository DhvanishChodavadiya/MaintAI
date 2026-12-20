
def generate_maintenance_recommendations(
    shap_values,
    feature_names,
    top_n=3
):
    """
    Generate maintenance suggestions from positive SHAP contributions.

    Positive SHAP values indicate that a feature increased
    the model's failure score.

    Args:
        shap_values: SHAP contributions for one machine.
        feature_names: Names of the corresponding features.
        top_n: Maximum number of recommendations to return.

    Returns:
        A list of maintenance recommendation dictionaries.
    """

    import numpy as np

    recommendations = {
        "Torque [Nm]": {
            "action": (
                "Inspect the machine for abnormal operating loads. "
                "Check whether the torque is within the specified range."
            ),
            "reason": "Torque increased the model's failure score."
        },
        "Tool wear [min]": {
            "action": (
                "Inspect the tool condition and compare its wear "
                "with the manufacturer's replacement specifications."
            ),
            "reason": "Tool wear increased the model's failure score."
        },
        "Rotational speed [rpm]": {
            "action": (
                "Check whether the rotational speed is within "
                "the machine's recommended operating range."
            ),
            "reason": "Rotational speed increased the model's failure score."
        },
        "Air temperature [K]": {
            "action": (
                "Inspect temperature readings and check the "
                "machine's cooling and ventilation conditions."
            ),
            "reason": "Air temperature increased the model's failure score."
        },
        "Process temperature [K]": {
            "action": (
                "Check process temperature against the machine's "
                "specified operating limits."
            ),
            "reason": "Process temperature increased the model's failure score."
        }
    }

    # Convert SHAP values into a one-dimensional array.
    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 2:
        if shap_values.shape[0] != 1:
            raise ValueError(
                "Please provide SHAP values for only one machine."
            )
        shap_values = shap_values[0]

    if shap_values.ndim != 1:
        raise ValueError("SHAP values must be one-dimensional.")

    if len(shap_values) != len(feature_names):
        raise ValueError(
            "The number of SHAP values must match the number of features."
        )

    # Find features that increased the failure score.
    positive_contributors = []

    for feature_name, shap_value in zip(feature_names, shap_values):

        # Remove preprocessing prefixes such as num__ and cat__.
        clean_name = feature_name.split("__")[-1]

        if shap_value > 0 and clean_name in recommendations:
            positive_contributors.append({
                "feature": clean_name,
                "shap_value": float(shap_value)
            })

    # Sort contributors by their SHAP contribution.
    positive_contributors.sort(
        key=lambda item: item["shap_value"],
        reverse=True
    )

    # Generate recommendations for the top contributors.
    results = []

    for contributor in positive_contributors[:top_n]:

        feature_name = contributor["feature"]

        results.append({
            "feature": feature_name,
            "shap_value": contributor["shap_value"],
            "reason": recommendations[feature_name]["reason"],
            "recommendation": recommendations[feature_name]["action"]
        })

    if not results:
        return [{
            "message": (
                "No supported positive SHAP contributors were found. "
                "No specific maintenance recommendation was generated."
            )
        }]

    return results
