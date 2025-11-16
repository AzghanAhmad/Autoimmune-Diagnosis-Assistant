# treatment_data.py (Fixed Version)
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Project root

# Load data with proper path
input_path = os.path.join(BASE_DIR, "data", "raw", "filtered_sample_1.2M.csv")
output_path = os.path.join(BASE_DIR, "data", "treatments.csv")

# Extract treatments
df = pd.read_csv(input_path)
treatments = df[df["trackable_type"] == "Treatment"]["trackable_name"].unique()

# Save with proper path
# Modify the saving line to:
pd.Series(treatments).to_csv(output_path, index=False, header=False)
print(f"Treatments file created at: {output_path}")