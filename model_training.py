# model_training.py
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

def load_data():
    """Optimized data loading with memory reduction"""
    X = pd.read_csv("data/processed/processed_symptoms.csv")
    y = pd.read_csv("data/processed/processed_diagnosis.csv").values.ravel()
    
    # Reduce memory usage
    X = X.astype(np.int8)
    return X, y

def train_models():
    print("🚀 Starting model training...")
    
    # Load data
    X, y = load_data()
    print(f"📊 Dataset shape: {X.shape}")
    print(f"Final class distribution:\n{pd.Series(y).value_counts()}")

    # Modified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        stratify=y
    )

    # Calculate class weights
    classes = np.unique(y)
    class_weights = compute_class_weight(
        'balanced', classes=classes, y=y
    )
    weight_dict = {i:w for i,w in enumerate(class_weights)}

    # --- Random Forest Training ---
    print("\n🌲 Training Random Forest...")
    rf = RandomForestClassifier(
        class_weight=weight_dict,
        n_estimators=100,
        max_depth=15,
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    
    with tqdm(total=rf.n_estimators, desc="Building trees") as pbar:
        for i in range(rf.n_estimators):
            rf.set_params(n_estimators=i+1)
            rf.fit(X_train, y_train)
            pbar.update(1)
    
    rf_test_pred = rf.predict(X_test)
    print(f"✅ Random Forest Accuracy: {accuracy_score(y_test, rf_test_pred):.2f}")
    joblib.dump(rf, "models/rf_model.pkl")
    
    # --- MLP Training ---
    print("\n🧠 Training Neural Network...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(100, 50),
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=True,
        batch_size=1024,
        random_state=42
    )
    
    mlp.fit(X_train, y_train)
    mlp_test_pred = mlp.predict(X_test)
    print(f"✅ Neural Network Accuracy: {accuracy_score(y_test, mlp_test_pred):.2f}")
    joblib.dump(mlp, "models/mlp_model.pkl")
    
    print("\n🎉 Training completed successfully!")

if __name__ == "__main__":
    train_models()