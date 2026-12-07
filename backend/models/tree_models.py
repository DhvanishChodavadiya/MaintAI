
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from backend.data.preprocessing import create_preprocessor


def create_random_forest_model():
    """
    Create a complete Random Forest pipeline.

    The pipeline preprocesses the input features before
    training the Random Forest classifier.
    """

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    return model_pipeline


def create_xgboost_model(scale_pos_weight=1):
    """
    Create a complete XGBoost pipeline.

    The pipeline preprocesses the input features before
    training the XGBoost classifier.
    """

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    return model_pipeline
