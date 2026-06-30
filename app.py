"""
app.py
-------
Streamlit dashboard: takes patient inputs from the sidebar,
runs the trained model, and shows the prediction + risk probability.
Run locally with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("metrics.json") as f:
        metrics = json.load(f)
    return model, scaler, metrics

model, scaler, metrics = load_artifacts()

st.title("❤️ Heart Disease Risk Predictor")
st.write(
    "This tool estimates heart disease risk from basic clinical inputs using a "
    "Random Forest model. **For educational/demo purposes only — not medical advice.**"
)

with st.expander("📊 Model performance (on held-out test data)"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{metrics['accuracy']}%")
    c2.metric("Precision", f"{metrics['precision']}%")
    c3.metric("Recall", f"{metrics['recall']}%")
    c4, c5 = st.columns(2)
    c4.metric("F1 Score", f"{metrics['f1_score']}%")
    c5.metric("ROC-AUC", f"{metrics['roc_auc']}%")

st.divider()
st.subheader("Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 90, 50)
    sex = st.selectbox("Sex", ["Male", "Female"])
    cp = st.selectbox("Chest Pain Type", [
        "Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"
    ])
    trestbps = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120)
    chol = st.slider("Cholesterol (mg/dl)", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
    thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)

with col2:
    restecg = st.selectbox("Resting ECG Result", ["Normal", "ST-T abnormality", "LV hypertrophy"])
    exang = st.selectbox("Exercise-Induced Angina", ["No", "Yes"])
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.2, 1.0, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST", ["Upsloping", "Flat", "Downsloping"])
    ca = st.slider("Major Vessels Colored (0-3)", 0, 3, 0)
    thal = st.selectbox("Thalassemia", ["Normal", "Fixed defect", "Reversible defect"])

# --- Encode inputs to match training format ---
input_data = pd.DataFrame([{
    "age": age,
    "sex": 1 if sex == "Male" else 0,
    "cp": ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"].index(cp),
    "trestbps": trestbps,
    "chol": chol,
    "fbs": 1 if fbs == "Yes" else 0,
    "restecg": ["Normal", "ST-T abnormality", "LV hypertrophy"].index(restecg),
    "thalach": thalach,
    "exang": 1 if exang == "Yes" else 0,
    "oldpeak": oldpeak,
    "slope": ["Upsloping", "Flat", "Downsloping"].index(slope),
    "ca": ca,
    "thal": ["Normal", "Fixed defect", "Reversible defect"].index(thal),
}])

st.divider()

if st.button("🔍 Predict Risk", use_container_width=True):
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    if prediction == 1:
        st.error(f"⚠️ **High Risk Detected** — Estimated probability: {probability*100:.1f}%")
        st.write("Recommend consulting a cardiologist for further evaluation.")
    else:
        st.success(f"✅ **Low Risk** — Estimated probability: {probability*100:.1f}%")
        st.write("Keep maintaining a healthy lifestyle!")

    st.progress(min(float(probability), 1.0))

st.divider()
st.caption("Built with scikit-learn + Streamlit · Model trained on synthetic clinical data for demonstration.")
