# utils/doctor_mapping.py
import os
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPECIALIST_MAPPING = {
    # Existing mappings
    "Chronic Fatigue Syndrome": "Internal Medicine Specialist",
    "Fibromyalgia": "Rheumatologist",
    "Vestibular Disorder": "Neurologist",
    "Possible Lupus": "Rheumatologist",
    "Migraine": "Neurologist",
    "Cystitis": "Urologist",
    "Vulvodynia": "Gynecologist",
    "Complex Regional Pain Syndrome": "Pain Management Specialist",
    "Spondylosis": "Orthopedist",
    "Anxiety Disorder": "Psychiatrist",
    "Depression": "Psychiatrist",
    "Cardiovascular Disease": "Cardiologist",
    "Gastrointestinal Disorder": "Gastroenterologist",
    "Diabetes": "Endocrinologist",
    "Thyroid Disorder": "Endocrinologist",
    "Nose Disorder": "ENT Specialist"
}

KEYWORD_MAPPING = {
    'cardio': 'Cardiologist',
    'neuro': 'Neurologist',
    'rheum': 'Rheumatologist',
    'gastro': 'Gastroenterologist',
    'psych': 'Psychiatrist',
    'allerg': 'Allergist',
    'endocrine': 'Endocrinologist',
    'pulmon': 'Pulmonologist',
    'derm': 'Dermatologist',
    'intestinal': 'Gastroenterologist',
    'mental': 'Psychiatrist',
    'heart': 'Cardiologist',
    'uro': 'Urologist',
    'gyne': 'Gynecologist'
}

def get_specialist(diagnosis):
    """Enhanced specialist mapping with normalization"""
    normalized = diagnosis.lower().strip()
    
    # Direct mapping check
    for key, specialist in SPECIALIST_MAPPING.items():
        if normalized == key.lower():
            return specialist
    
    # Keyword mapping
    for key, specialist in KEYWORD_MAPPING.items():
        if key in normalized:
            return specialist
    
    # Fallback checks
    if any(word in normalized for word in ['chronic', 'autoimmune']):
        return "Internal Medicine Specialist"
    if any(word in normalized for word in ['pain', 'ache']):
        return "Pain Management Specialist"
    
    return "General Physician"

def create_mapping():
    """Create and save doctor mapping using new dataset"""
    input_path = os.path.join(BASE_DIR, "data", "raw", "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    output_path = os.path.join(BASE_DIR, "models", "doctor_mapping.pkl")

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"CSV file not found at: {input_path}")

    df = pd.read_csv(input_path)
    diseases = df.iloc[:, 0].unique()
    
    # Create mapping
    doctor_mapping = {disease: get_specialist(disease) for disease in diseases}
    
    # Save mapping
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(doctor_mapping, output_path)
    print(f"Doctor mapping saved to {output_path}")
    print("Sample mappings:", list(doctor_mapping.items())[:5])

if __name__ == "__main__":
    create_mapping()