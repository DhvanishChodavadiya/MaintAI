
from backend.data.validation import load_dataset
from backend.data.preprocessing import prepare_features_and_target
from backend.data.splitting import split_train_validation_test


# Load dataset
df = load_dataset()

# Prepare features and target
X, y = prepare_features_and_target(df)

# Split into three datasets
(
    X_train,
    X_validation,
    X_test,
    y_train,
    y_validation,
    y_test
) = split_train_validation_test(X, y)

# Display dataset sizes
print("\nDATASET SPLIT RESULTS")
print("=" * 50)

print("Training features:", X_train.shape)
print("Validation features:", X_validation.shape)
print("Testing features:", X_test.shape)

print("\nFAILURE DISTRIBUTION")
print("=" * 50)

print("Original:", y.mean())
print("Training:", y_train.mean())
print("Validation:", y_validation.mean())
print("Testing:", y_test.mean())

print("\nDATA SPLITTING COMPLETED SUCCESSFULLY!")
