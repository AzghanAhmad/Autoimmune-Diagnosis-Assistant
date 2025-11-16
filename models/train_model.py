# models/train_model.py
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score

# Configure paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Project root
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

def train_models():
    # Load processed data
    X = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "processed_symptoms.csv"))
    y = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "processed_diagnosis.csv")).values.ravel()

    # Data diagnostics
    print("\n=== Data Diagnostics ===")
    print("Class distribution:\n", pd.Series(y).value_counts())  # Changed y_encoded to y
    print("\nSample normalized features:")
    print(X.describe())
    print("\nMissing values:", X.isnull().sum().sum())

    # Initialize model
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight='balanced',
        min_samples_split=10,
        random_state=42
    )

    # Cross-validation
    scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
    print(f"\nRandom Forest Cross-Val Accuracy: {scores.mean():.2f} (±{scores.std():.2f})")

    # Feature importance analysis
    rf.fit(X, y)  # Changed y_encoded to y
    plt.barh(X.columns, rf.feature_importances_)
    plt.title("Feature Importance Analysis")
    plt.show()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)  # Changed y_encoded to y

    # Final training
    rf.fit(X_train, y_train)
    print("\nRandom Forest Test Accuracy:", rf.score(X_test, y_test))

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.pkl"))

if __name__ == "__main__":
    train_models()