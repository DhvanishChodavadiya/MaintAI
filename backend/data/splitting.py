
from sklearn.model_selection import train_test_split


def split_train_validation_test(
    X,
    y,
    train_size=0.70,
    validation_size=0.15,
    test_size=0.15,
    random_state=42
):
    """
    Split data into training, validation and test datasets.

    Uses stratification to preserve class proportions.
    """

    total_size = train_size + validation_size + test_size

    if abs(total_size - 1.0) > 1e-9:
        raise ValueError("Dataset split sizes must add up to 1.")

    if min(train_size, validation_size, test_size) <= 0:
        raise ValueError("All split sizes must be greater than zero.")

    # First: separate training data from temporary data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=random_state,
        stratify=y
    )

    # Second: divide temporary data into validation and test
    relative_test_size = test_size / (validation_size + test_size)

    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=random_state,
        stratify=y_temp
    )

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )
