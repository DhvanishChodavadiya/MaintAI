
from backend.data.validation import load_dataset
from backend.data.preprocessing import prepare_features_and_target
from backend.data.splitting import split_train_validation_test
from backend.models.tree_models import create_xgboost_model
from evaluation.threshold_analysis import (
    evaluate_thresholds,
    select_threshold_for_recall,
)


MINIMUM_RECALL = 0.85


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

    # Calculate the class ratio using training data only.
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    training_class_ratio = negative_count / positive_count

    class_weights = [
        1,
        5,
        10,
        20,
        training_class_ratio,
    ]

    print("\nXGBoost Class Weight Experiment")
    print("-" * 60)
    print(f"Training failures: {positive_count}")
    print(f"Training non-failures: {negative_count}")
    print(f"Training class ratio: {training_class_ratio:.2f}")

    experiment_results = []

    for class_weight in class_weights:
        print(f"\nTesting scale_pos_weight = {class_weight:.2f}")

        model = create_xgboost_model(
            scale_pos_weight=class_weight
        )

        # Train using training data only.
        model.fit(X_train, y_train)

        # Evaluate using validation data only.
        threshold_results = evaluate_thresholds(
            model,
            X_validation,
            y_validation,
        )

        try:
            best_result = select_threshold_for_recall(
                threshold_results,
                min_recall=MINIMUM_RECALL,
            )

            result = {
                "scale_pos_weight": class_weight,
                "threshold": best_result["threshold"],
                "precision": best_result["precision"],
                "recall": best_result["recall"],
                "f1_score": best_result["f1_score"],
                "confusion_matrix": best_result["confusion_matrix"],
            }

            experiment_results.append(result)

            print(f"Selected threshold: {result['threshold']:.2f}")
            print(f"Precision: {result['precision']:.4f}")
            print(f"Recall: {result['recall']:.4f}")
            print(f"F1-score: {result['f1_score']:.4f}")
            print(f"Confusion matrix: {result['confusion_matrix']}")

        except ValueError:
            print(
                "No threshold achieved the required "
                f"recall of {MINIMUM_RECALL:.0%}."
            )

    # Display a comparison of successful experiments.
    if experiment_results:
        print("\n\nFINAL VALIDATION COMPARISON")
        print("-" * 75)

        for result in experiment_results:
            print(
                f"Weight: {result['scale_pos_weight']:.2f} | "
                f"Threshold: {result['threshold']:.2f} | "
                f"Precision: {result['precision']:.4f} | "
                f"Recall: {result['recall']:.4f} | "
                f"F1: {result['f1_score']:.4f}"
            )


if __name__ == "__main__":
    main()
