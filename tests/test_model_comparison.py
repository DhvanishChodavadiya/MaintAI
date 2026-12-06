
from backend.data.validation import load_dataset
from backend.data.preprocessing import prepare_features_and_target
from backend.data.splitting import split_train_validation_test

from backend.models.baseline import create_baseline_model
from backend.models.tree_models import (
    create_random_forest_model,
    create_xgboost_model
)

from evaluation.threshold_analysis import (
    evaluate_thresholds,
    select_threshold_for_recall,
    generate_fine_grained_thresholds
)


MINIMUM_REQUIRED_RECALL = 0.85


def create_models():
    """
    Return all models that we want to compare.
    """

    return {
        "Logistic Regression": create_baseline_model(),
        "Random Forest": create_random_forest_model(),
        "XGBoost": create_xgboost_model()
    }


def train_and_compare_models():
    """
    Train each model and compare its validation performance.
    """

    print("Loading dataset...")
    dataset = load_dataset()

    X, y = prepare_features_and_target(dataset)

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = split_train_validation_test(X, y)

    print("\nDataset split completed.")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_validation)}")
    print(f"Test samples: {len(X_test)}")

    models = create_models()
    thresholds = generate_fine_grained_thresholds()

    comparison_results = []

    trained_models = {}

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")
        model.fit(X_train, y_train)

        trained_models[model_name] = model

        print(f"Evaluating {model_name} on validation data...")

        threshold_results = evaluate_thresholds(
            model,
            X_validation,
            y_validation,
            thresholds=thresholds
        )

        selected_result = select_threshold_for_recall(
            threshold_results,
            min_recall=MINIMUM_REQUIRED_RECALL
        )

        comparison_results.append({
            "model": model_name,
            "threshold": selected_result["threshold"],
            "precision": selected_result["precision"],
            "recall": selected_result["recall"],
            "f1_score": selected_result["f1_score"],
            "confusion_matrix": selected_result["confusion_matrix"]
        })

        print(f"\n{model_name} results:")
        print(f"Selected threshold: {selected_result['threshold']:.2f}")
        print(f"Precision: {selected_result['precision']:.4f}")
        print(f"Recall: {selected_result['recall']:.4f}")
        print(f"F1 score: {selected_result['f1_score']:.4f}")

    comparison_table = pd.DataFrame(comparison_results)

    print("\nVALIDATION CONFUSION MATRICES")
    print("=" * 65)

    for result in comparison_results:
        print(f"\n{result['model']}")
        print(result["confusion_matrix"])

    print("\nMODEL COMPARISON")
    print("=" * 65)
    print(
        comparison_table.sort_values(
            by="precision",
            ascending=False
        ).to_string(index=False)
    )

    # Select the best model using validation precision.
    # All models in this comparison already meet the recall requirement.
    best_result = max(
        comparison_results,
        key=lambda result: result["precision"]
    )

    best_model_name = best_result["model"]
    best_model = trained_models[best_model_name]
    best_threshold = best_result["threshold"]

    print("\nFINAL TEST EVALUATION")
    print("=" * 65)
    print(f"Selected model: {best_model_name}")
    print(f"Selected threshold: {best_threshold:.2f}")

    test_results = evaluate_thresholds(
        best_model,
        X_test,
        y_test,
        thresholds=[best_threshold]
    )

    final_result = test_results.iloc[0]

    print(f"Test precision: {final_result['precision']:.4f}")
    print(f"Test recall: {final_result['recall']:.4f}")
    print(f"Test F1 score: {final_result['f1_score']:.4f}")
    print(f"Test confusion matrix: {final_result['confusion_matrix']}")


if __name__ == "__main__":
    import pandas as pd

    train_and_compare_models()
