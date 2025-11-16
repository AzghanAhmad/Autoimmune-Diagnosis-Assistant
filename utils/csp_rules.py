# utils/csp_rules.py
import os
import pandas as pd
import joblib
from tqdm import tqdm
from threshold import ThresholdChecker  # Absolute import

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Rest of the file remains unchanged
# Rest of the file remains the same
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class ThresholdChecker:
    """Serializable class for threshold checking"""
    def __init__(self, threshold):
        self.threshold = threshold
        
    def __call__(self, x):
        return x >= self.threshold

def generate_rules():
    input_path = os.path.join(BASE_DIR, "data", "raw", "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    output_path = os.path.join(BASE_DIR, "models", "csp_rules.pkl")
    
    # Load label encoder to get valid classes
    le = joblib.load(os.path.join(BASE_DIR, "models", "label_encoder.pkl"))
    
    df = pd.read_csv(input_path)
    filtered_df = df[df.iloc[:,0].isin(le.classes_)]  # Align with processed data
    
    disease_symptoms = filtered_df.groupby(filtered_df.columns[0]).mean()
    
    rules = {}
    for disease, row in tqdm(disease_symptoms.iterrows(), 
                            total=len(disease_symptoms), 
                            desc="Generating rules"):
        # Get symptoms with frequency > 0.5
        relevant_symptoms = row[row > 0.5].index.tolist()
        rules[disease] = [(symptom, ThresholdChecker(0.5)) for symptom in relevant_symptoms]
    
    # Save rules
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(rules, output_path)
    print(f"\nSuccessfully generated {len(rules)} disease rules")

if __name__ == "__main__":
    generate_rules()