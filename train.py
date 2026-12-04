"""
Step 0 (preparation): train the model and save it to disk.

This is not part of the pipeline itself and runs only once — the batch script
only loads the model. Dataset: Iris, the same one used in practice-6.
"""

import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from db import FEATURE_COLUMNS

MODEL_PATH = "model.pkl"


def main() -> None:
    data = load_iris()

    # Train on a DataFrame whose column names match the input_data table.
    # scikit-learn then stores them in model.feature_names_in_ and raises an
    # error at inference time if the columns ever drift in name or order —
    # the failure is loud instead of silently wrong predictions.
    X = pd.DataFrame(data.data, columns=FEATURE_COLUMNS)
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # The artifact is self-contained: model + class names + feature order.
    joblib.dump(
        {
            "model": model,
            "target_names": list(data.target_names),
            "feature_columns": FEATURE_COLUMNS,
        },
        MODEL_PATH,
    )
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
