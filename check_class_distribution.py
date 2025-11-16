# check_class_distribution.py
import pandas as pd
import os

def analyze_dataset():
    # Get current script location
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(BASE_DIR, "data", "raw", "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    
    print(f"Checking path: {input_path}")
    
    if not os.path.exists(input_path):
        print("\n❌ File not found. Please verify:")
        print(f"1. File exists at: {input_path}")
        print("2. File name is EXACTLY 'Final_Augmented_dataset_Diseases_and_Symptoms.csv'")
        print("3. File is in the correct 'data/raw' directory")
        return
    
    df = pd.read_csv(input_path)
    class_dist = df.iloc[:, 0].value_counts().reset_index()
    class_dist.columns = ['Disease', 'Count']
    
    print("\n✅ Class Distribution Analysis:")
    print(class_dist)
    print("\n⚠️ Classes with <5 samples:")
    print(class_dist[class_dist['Count'] < 5])

if __name__ == "__main__":
    analyze_dataset()