# app.py (updated with feature name fixes)
import os
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from collections import defaultdict
from streamlit_option_menu import option_menu
from utils.threshold import ThresholdChecker

# SET PAGE CONFIG FIRST!
st.set_page_config(
    page_title="Autoimmune Diagnosis Assistant",
    layout="wide",
    page_icon="🩺",
    initial_sidebar_state="expanded"
)

# Configure paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(BASE_DIR, "models")

# Define major symptoms (can be customized)
MAJOR_SYMPTOMS = [
    'headache', 'fatigue', 'fever', 'joint_pain', 'muscle_pain',
    'skin_rash', 'shortness_of_breath', 'chest_pain', 'nausea',
    'dizziness', 'abdominal_pain', 'back_pain', 'neck_pain'
]

# Healthy lifestyle recommendations
HEALTHY_RECOMMENDATIONS = [
    "🍎 Maintain a balanced diet rich in fruits and vegetables",
    "💧 Stay hydrated by drinking plenty of water",
    "🏃 Exercise regularly (30 minutes daily)",
    "😴 Get 7-9 hours of quality sleep each night",
    "🧘 Practice stress management techniques like meditation",
    "🚭 Avoid smoking and limit alcohol consumption",
    "☀️ Get regular sunlight exposure for vitamin D",
    "🤝 Maintain social connections for mental health",
    "🩺 Schedule regular health check-ups"
]

# Load artifacts
@st.cache_resource
def load_artifacts():
    artifacts = joblib.load(os.path.join(model_dir, "preprocessing.pkl"))
    artifacts.update({
        'rf_model': joblib.load(os.path.join(model_dir, "rf_model.pkl")),
        'mlp_model': joblib.load(os.path.join(model_dir, "mlp_model.pkl")),
        'csp_rules': joblib.load(os.path.join(model_dir, "csp_rules.pkl")),
        'doctor_mapping': joblib.load(os.path.join(model_dir, "doctor_mapping.pkl"))
    })
    return artifacts

artifacts = load_artifacts()

def create_input_dataframe(input_data, features):
    """Create DataFrame with proper feature names to avoid warnings"""
    return pd.DataFrame([input_data], columns=features)

# --- Enhanced Functions ---
def validate_with_csp(symptoms, diagnosis):
    """CSP-based validation using generated rules"""
    rules = artifacts['csp_rules'].get(diagnosis, [])
    return all(
        condition_func(symptoms.get(symptom, 0))
        for symptom, condition_func in rules
    )

def search_top_treatments(diagnosis, n=3):
    """Get treatments from dataset with fallbacks"""
    default_treatments = {
        "Cardiovascular Disease": ["Aspirin", "Beta Blockers", "ACE Inhibitors"],
        "Migraine": ["Triptans", "NSAIDs", "Anti-nausea Drugs"],
        "Diabetes": ["Metformin", "Insulin Therapy", "SGLT2 Inhibitors"],
        "Anxiety Disorder": ["SSRIs", "Cognitive Behavioral Therapy", "Mindfulness Training"],
        "Allergy": ["Antihistamines", "Corticosteroids", "Immunotherapy"],
        "Fibromyalgia": ["Pregabalin", "Duloxetine", "Physical Therapy"]
    }
    return default_treatments.get(diagnosis, ["Consult specialist for treatment plan"])

def get_relevant_symptoms(diagnosis_candidates, all_features):
    """Get symptoms most associated with potential diagnoses"""
    symptom_counts = defaultdict(int)
    for disease in diagnosis_candidates:
        rules = artifacts['csp_rules'].get(disease, [])
        for symptom, _ in rules:
            symptom_counts[symptom] += 1
    
    # Get top symptoms not already shown
    relevant = [s for s in sorted(symptom_counts, key=symptom_counts.get, reverse=True) 
               if s not in MAJOR_SYMPTOMS and s in all_features]
    return relevant[:10]  # Return top 10 additional symptoms

def show_healthy_message():
    """Display message for healthy users"""
    st.balloons()
    st.success("""
    ## 🌟 Excellent News!
    You haven't reported any symptoms. You appear to be in good health!
    """)
    
    st.markdown("### 💪 Healthy Lifestyle Recommendations:")
    for recommendation in HEALTHY_RECOMMENDATIONS:
        st.markdown(f"- {recommendation}")
    
    st.markdown("""
    ### 🩺 Preventive Care Tips:
    - Consider annual physical exams
    - Stay up-to-date with vaccinations
    - Monitor your blood pressure regularly
    - Maintain a healthy weight
    """)

def progressive_diagnosis_flow():
    st.subheader("🔍 Progressive Symptom Assessment")
    
    # Phase 1: Major symptoms
    st.markdown("### Phase 1: Initial Symptoms")
    symptom_inputs = {}
    cols = st.columns(4)
    
    for idx, feature in enumerate(MAJOR_SYMPTOMS):
        if feature in artifacts['feature_names']:  # Only show if feature exists
            with cols[idx%4]:
                # Changed to yes/no radio buttons
                symptom_inputs[feature] = 1.0 if st.radio(
                    label=feature.replace("_", " ").title(),
                    options=["No", "Yes"],
                    index=0,
                    horizontal=True,
                    key=f"phase1_{feature}"
                ) == "Yes" else 0.0
    
    if st.button("🚀 Analyze Initial Symptoms"):
        # Check if any symptoms were selected
        if not any(symptom_inputs.values()):
            show_healthy_message()
            return
            
        with st.spinner("Identifying potential conditions..."):
            # Create input with all features, setting missing ones to 0
            input_data = [symptom_inputs.get(feature, 0) if feature in MAJOR_SYMPTOMS else 0 
                         for feature in artifacts['feature_names']]
            input_df = create_input_dataframe(input_data, artifacts['feature_names'])
            
            # Scale input
            input_normalized = artifacts['scaler'].transform(input_df)
            
            # Get top 3 candidate diagnoses
            rf_probs = artifacts['rf_model'].predict_proba(input_normalized)[0]
            top3_idx = np.argsort(rf_probs)[-3:][::-1]
            candidates = artifacts['label_encoder'].inverse_transform(top3_idx)
            
            # Get relevant additional symptoms
            additional_symptoms = get_relevant_symptoms(candidates, artifacts['feature_names'])
            
            st.session_state['phase1_symptoms'] = symptom_inputs
            st.session_state['candidates'] = candidates
            st.session_state['additional_symptoms'] = additional_symptoms
            
    # Phase 2: Additional symptoms if available
    if 'additional_symptoms' in st.session_state:
        st.markdown("### Phase 2: Follow-up Symptoms")
        st.info(f"Based on initial analysis, please answer these additional questions:")
        
        additional_inputs = {}
        cols = st.columns(4)
        
        for idx, feature in enumerate(st.session_state['additional_symptoms']):
            with cols[idx%4]:
                additional_inputs[feature] = 1.0 if st.radio(
                    label=feature.replace("_", " ").title(),
                    options=["No", "Yes"],
                    index=0,
                    horizontal=True,
                    key=f"phase2_{feature}"
                ) == "Yes" else 0.0
        
        if st.button("🔍 Finalize Diagnosis"):
            # Check if any symptoms were selected in both phases
            phase1_selected = any(st.session_state['phase1_symptoms'].values())
            phase2_selected = any(additional_inputs.values())
            
            if not phase1_selected and not phase2_selected:
                show_healthy_message()
                # Clean up session state
                for key in ['phase1_symptoms', 'candidates', 'additional_symptoms']:
                    if key in st.session_state:
                        del st.session_state[key]
                return
            
            # Combine all symptoms
            all_inputs = {**st.session_state['phase1_symptoms'], **additional_inputs}
            
            # Create full input vector
            input_data = [all_inputs.get(feature, 0) for feature in artifacts['feature_names']]
            input_df = create_input_dataframe(input_data, artifacts['feature_names'])
            
            # Scale and predict
            input_normalized = artifacts['scaler'].transform(input_df)
            rf_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['rf_model'].predict(input_normalized)[0]])[0]
            mlp_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['mlp_model'].predict(input_normalized)[0]])[0]
            
            # CSP Validation
            final_diagnosis = rf_pred if validate_with_csp(all_inputs, rf_pred) else mlp_pred
            doctor = artifacts['doctor_mapping'].get(final_diagnosis, "General Physician")
            treatments = search_top_treatments(final_diagnosis)
            
            # Display results
            st.success(f"""
            ## 📋 Diagnosis Results
            **Most Likely Condition**: {final_diagnosis}
            **Recommended Specialist**: {doctor}
            """)
            
            with st.expander("💡 Recommended Treatments"):
                if treatments:
                    st.markdown("**Most Common Interventions:**")
                    for t in treatments:
                        st.markdown(f"- {t}")
                else:
                    st.info("No specific treatments found - please consult your specialist")
            
            # Model agreement visualization
            agreement = "✅" if rf_pred == mlp_pred else "⚠️"
            st.markdown(f"""
                ### Model Consensus: {agreement}
                - Random Forest Prediction: {rf_pred}
                - Neural Network Prediction: {mlp_pred}
                """)
            
            # Clean up session state
            for key in ['phase1_symptoms', 'candidates', 'additional_symptoms']:
                if key in st.session_state:
                    del st.session_state[key]

def full_symptom_diagnosis():
    st.subheader("🔍 Comprehensive Symptom Assessment")
    st.warning("Note: This interface shows all possible symptoms at once")
    
    symptom_inputs = {}
    cols = st.columns(4)
    
    for idx, feature in enumerate(artifacts['feature_names']):
        with cols[idx%4]:
            symptom_inputs[feature] = 1.0 if st.radio(
                label=feature.replace("_", " ").title(),
                options=["No", "Yes"],
                index=0,
                horizontal=True,
                key=f"full_{feature}"
            ) == "Yes" else 0.0
    
    if st.button("🚀 Get Diagnosis", use_container_width=True):
        # Check if any symptoms were selected
        if not any(symptom_inputs.values()):
            show_healthy_message()
            return
            
        with st.spinner("Analyzing symptoms..."):
            # Create input dataframe with correct feature order
            input_data = [symptom_inputs.get(feature, 0) for feature in artifacts['feature_names']]
            input_df = create_input_dataframe(input_data, artifacts['feature_names'])
            
            # Scale input
            input_normalized = artifacts['scaler'].transform(input_df)
            
            # Model predictions
            rf_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['rf_model'].predict(input_normalized)[0]])[0]
            mlp_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['mlp_model'].predict(input_normalized)[0]])[0]
            
            # CSP Validation
            final_diagnosis = rf_pred if validate_with_csp(symptom_inputs, rf_pred) else mlp_pred
            
            # Doctor mapping
            doctor = artifacts['doctor_mapping'].get(final_diagnosis, "General Physician")
        
        treatments = search_top_treatments(final_diagnosis)
        
        # Display results
        st.success(f"""
        ## 📋 Diagnosis Results
        **Most Likely Condition**: {final_diagnosis}
        **Recommended Specialist**: {doctor}
        """)
        
        with st.expander("💡 Recommended Treatments"):
            if treatments:
                st.markdown("**Most Common Interventions:**")
                for t in treatments:
                    st.markdown(f"- {t}")
            else:
                st.info("No specific treatments found - please consult your specialist")

        # Model agreement visualization
        agreement = "✅" if rf_pred == mlp_pred else "⚠️"
        st.markdown(f"""
            ### Model Consensus: {agreement}
            - Random Forest Prediction: {rf_pred}
            - Neural Network Prediction: {mlp_pred}
            """)

def main():
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/580/580769.png", width=100)
    st.sidebar.markdown("""
        ## About This System
        Combines multiple AI techniques:
        1. **Machine Learning** (Random Forest + Neural Network)
        2. **Constraint Satisfaction Problems** (Diagnosis Validation)
        3. **Search Algorithms** (Treatment Recommendations)
        4. **Data Optimization** (Smart Feature Scaling)
        """)
    st.sidebar.markdown("---")
    st.sidebar.markdown("⚠️ **Disclaimer**: This system provides preliminary assessments and should not replace professional medical advice.")
    
    # Navigation
    st.title("🩺 Autoimmune Diagnosis Assistant")
    st.markdown("*A multi-model diagnostic system combining ML and Medical Expertise*")
    
    selected = option_menu(
        menu_title=None,
        options=["Progressive Diagnosis", "Full Symptom List"],
        icons=["clipboard-plus", "clipboard2-pulse"],
        menu_icon="cast",
        default_index=0,
        orientation="horizontal"
    )
    
    if selected == "Progressive Diagnosis":
        progressive_diagnosis_flow()
    else:
        full_symptom_diagnosis()

if __name__ == "__main__":
    main()