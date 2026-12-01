
from backend.data.validation import load_dataset
from backend.data.preprocessing import prepare_features_and_target
from backend.data.splitting import split_train_validation_test
from backend.models.baseline import create_baseline_model
from evaluation.threshold_analysis import (
    evaluate_thresholds,
    select_threshold_for_recall,
    generate_fine_grained_thresholds
)


# --------------------------------------------------
# 1. Load and prepare dataset
# --------------------------------------------------

df = load_dataset()
X, y = prepare_features_and_target(df)


# --------------------------------------------------
# 2. Split into training, validation and test sets
# --------------------------------------------------

(
    X_train,
    X_validation,
    X_test,
    y_train,
    y_validation,
    y_test
) = split_train_validation_test(X, y)


# --------------------------------------------------
# 3. Create and train the model
# --------------------------------------------------

model = create_baseline_model()

print("\nTRAINING MODEL")
print("=" * 60)

model.fit(X_train, y_train)

print("Model training completed!")



# --------------------------------------------------
# 4. Select threshold using validation data only
# --------------------------------------------------

print("\nVALIDATION THRESHOLD ANALYSIS")
print("=" * 60)

# Generate thresholds from 0.05 to 0.95
thresholds = generate_fine_grained_thresholds()

print(f"Number of thresholds tested: {len(thresholds)}")

validation_results = evaluate_thresholds(
    model,
    X_validation,
    y_validation,
    thresholds=thresholds
)

# Select the highest threshold satisfying minimum recall
minimum_recall = 0.85

selected = select_threshold_for_recall(
    validation_results,
    min_recall=minimum_recall
)

selected_threshold = selected["threshold"]

print("\nSELECTED THRESHOLD")
print("=" * 60)
print(f"Minimum required recall: {minimum_recall:.0%}")
print(f"Selected threshold: {selected_threshold:.2f}")
print(f"Validation precision: {selected['precision']:.4f}")
print(f"Validation recall: {selected['recall']:.4f}")
print(f"Validation F1 score: {selected['f1_score']:.4f}")
print(f"Validation confusion matrix: {selected['confusion_matrix']}")

# Display the 10 highest tested thresholds
# that satisfy the recall requirement
eligible_results = validation_results[
    validation_results["recall"] >= minimum_recall
].sort_values("threshold", ascending=False)

print("\nTOP 10 ELIGIBLE THRESHOLDS")
print("=" * 60)

print(
    eligible_results[
        ["threshold", "precision", "recall", "f1_score"]
    ].head(10).to_string(index=False)
)


# --------------------------------------------------
# 5. Final evaluation using untouched test data
# --------------------------------------------------

print("\nFINAL TEST EVALUATION")
print("=" * 60)

test_results = evaluate_thresholds(
    model,
    X_test,
    y_test,
    thresholds=[selected_threshold]
)

final_result = test_results.iloc[0]

print(f"Test threshold: {final_result['threshold']:.2f}")
print(f"Test precision: {final_result['precision']:.4f}")
print(f"Test recall: {final_result['recall']:.4f}")
print(f"Test F1 score: {final_result['f1_score']:.4f}")
print(f"Test confusion matrix: {final_result['confusion_matrix']}")

print("\nTRAINING AND EVALUATION COMPLETED!")
