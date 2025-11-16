# utils/data_processing.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def process_augmented_data():
    # Path configuration
    input_path = os.path.join(BASE_DIR, "data", "raw", "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    output_symptoms = os.path.join(BASE_DIR, "data", "processed", "processed_symptoms.csv")
    output_diagnosis = os.path.join(BASE_DIR, "data", "processed", "processed_diagnosis.csv")
    model_dir = os.path.join(BASE_DIR, "models")

    # Read data
    df = pd.read_csv(input_path)
    
    # 1. Class Distribution Analysis
    class_dist = df.iloc[:, 0].value_counts()
    print("Initial Class Distribution:")
    print(f"Total diseases: {len(class_dist)}")
    print(f"Max samples: {class_dist.max()}")
    print(f"Min samples: {class_dist.min()}")

    # 2. Filter rare classes
    min_samples = 5
    valid_classes = class_dist[class_dist >= min_samples].index
    filtered_df = df[df.iloc[:, 0].isin(valid_classes)]
    
    print(f"\nFiltering results:")
    print(f"Original samples: {len(df)}")
    print(f"Remaining samples: {len(filtered_df)}")
    print(f"Removed {len(df) - len(filtered_df)} samples")
    print(f"Remaining diseases: {len(valid_classes)}")

    # 3. Process filtered data
    diseases = filtered_df.iloc[:, 0]
    symptoms = filtered_df.iloc[:, 1:].astype(np.int8)

    # 4. Save feature names and create scaler
    feature_names = symptoms.columns.tolist()
    scaler = MinMaxScaler()
    symptoms_scaled = scaler.fit_transform(symptoms)

    # 5. Encode diagnoses
    le = LabelEncoder()
    encoded_diagnosis = le.fit_transform(diseases)

    # 6. Save processed data
    os.makedirs(os.path.dirname(output_symptoms), exist_ok=True)
    pd.DataFrame(symptoms_scaled, columns=feature_names).to_csv(output_symptoms, index=False)
    pd.Series(encoded_diagnosis).to_csv(output_diagnosis, index=False)

    # 7. Save artifacts
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump({
        'feature_names': feature_names,
        'scaler': scaler,
        'label_encoder': le
    }, os.path.join(model_dir, "preprocessing.pkl"))
    
    print("\nProcessing completed successfully")

if __name__ == "__main__":
    process_augmented_data()