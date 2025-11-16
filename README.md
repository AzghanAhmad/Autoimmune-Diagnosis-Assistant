# Autoimmune Diagnosis Assistant 🩺

A **multi-model diagnostic system** combining **Machine Learning**, **Constraint Satisfaction Problems (CSP)**, and **Search Algorithms** to provide **preliminary autoimmune disease assessments** based on user-reported symptoms.

> ⚠️ **Disclaimer**: This system provides **preliminary assessments only** and **should not replace professional medical advice**. Always consult a qualified healthcare provider for diagnosis and treatment.

---

## 🚀 Live Demo
Run locally using Streamlit:
```bash
streamlit run app.py
```
- **Local URL**: `http://localhost:8501`
- **Network URL**: `http://<your-ip>:8501`

---

## 📂 Project Structure

```
PROJECT/
│
├── data/
│   ├── processed/
│   ├── raw/
│   │   └── treatments.csv
│   └── models/
│       ├── csp_rules.pkl
│       ├── doctor_mapping.pkl
│       ├── label_encoder.pkl
│       ├── mlp_model.pkl
│       ├── preprocessing.pkl
│       ├── rf_model.pkl
│       ├── scaler.pkl
│       └── train_model.py
│
├── utils/
│   ├── __pycache__/
│   ├── common.py
│   ├── csp_rules.py
│   ├── data_processing.py
│   ├── doctor_mapping.py
│   ├── __init__.py
│   ├── threshold.py
│   └── treatment_data.py
│
├── venv/                   # Virtual environment (gitignored)
│
├── app.py                  # Main Streamlit frontend
├── model_train.py          # Model training script
├── .gitignore
└── README.md               # This file
```

---

## 🧠 Core Technologies

| Component                  | Purpose |
|---------------------------|---------|
| **Random Forest + MLP**    | Predict disease probability from symptoms |
| **CSP (Constraint Satisfaction)** | Validate diagnosis using medical rules |
| **Search Algorithms**      | Recommend treatments & specialists |
| **Smart Feature Scaling**  | Optimize input data for ML models |

---

## 🎯 Features

### Progressive Symptom Assessment
- **Phase 1**: Initial screening with 5 key symptoms:
  - Headache  
  - Nausea  
  - Fatigue  
  - Dizziness  
  - Fever  

> Each symptom uses a **Yes / No** toggle.

### Multi-Stage Diagnosis Pipeline
1. **ML Prediction** → Probability scores  
2. **CSP Validation** → Rule-based confirmation  
3. **Treatment Search** → Personalized recommendations  
4. **Specialist Mapping** → Recommended doctor type  

---

## 🛠️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/autoimmune-diagnosis-assistant.git
cd autoimmune-diagnosis-assistant
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate    # Linux/Mac
# or
venv\Scripts\activate       # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
> If missing, generate using:  
> `pip freeze > requirements.txt`

### 4. Run the App
```bash
streamlit run app.py
```

---

## 📊 Data & Models

- `data/raw/treatments.csv` – treatment dataset  
- Pre-trained models in `data/models/`:
  - `rf_model.pkl` – Random Forest  
  - `mlp_model.pkl` – Neural Network  
  - `csp_rules.pkl` – Diagnostic rule engine  
  - `scaler.pkl`, `preprocessing.pkl`, `label_encoder.pkl`  

Models are trained using `model_train.py`.

---

## 🔧 Development

### Train Models
```bash
python model_train.py
```

### Update CSP Rules
Modify:
```
utils/csp_rules.py
```

### Add New Treatments
Update:
```
data/raw/treatments.csv
```

---

## 🩺 Sample Output Flow

```
User Input:
- Headache: Yes
- Nausea: Yes
- Fatigue: Yes
- Dizziness: No
- Fever: No

→ ML Prediction: Lupus (78%), Sjögren's (65%)  
→ CSP Validation: Lupus confirmed  
→ Treatment: Hydroxychloroquine, Rest, Hydration  
→ Specialist: Rheumatologist  
```

---

## 🤝 Contributing

1. Fork the repository  
2. Create a feature branch  
3. Commit your changes  
4. Push and submit a Pull Request  

---

## ⚖️ License

MIT License — free to use, modify, and distribute.

---

## 👨‍💻 Author

**Your Name**  
GitHub: [@yourusername](https://github.com/yourusername)  
Built with ❤️ using **Streamlit + Scikit-learn + Python**

---

**Not a substitute for medical expertise. Use responsibly.**
