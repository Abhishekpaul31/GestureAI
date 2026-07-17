"""
train_model.py
Trains a RandomForest classifier on the hand landmark data collected via collect_data.py.

Output: gesture_model.pkl
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

DATA_FILE = "gesture_data.csv"
MODEL_FILE = "gesture_model.pkl"


def main():
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df)} samples across {df['label'].nunique()} gestures.")
    print(df["label"].value_counts())

    X = df.drop("label", axis=1)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nTest Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(model, MODEL_FILE)
    print(f"\nModel saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
