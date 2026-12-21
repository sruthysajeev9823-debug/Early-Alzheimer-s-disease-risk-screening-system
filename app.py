import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Early Alzheimer's Risk Screening", page_icon="🧠", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("models/alzheimers_pipeline.joblib")

model = load_model()

st.title("🧠 Early Alzheimer's Disease Risk Screening System")
st.markdown("Powered by a **Tuned Gradient Boosting Pipeline** (`95.12%` Test Accuracy | `92.1%` Recall | `0.9483` ROC-AUC).")
st.warning("**Clinical Disclaimer:** Screening decision-support tool only—not a medical diagnosis. Refer high-risk results to a neurologist.")

st.subheader("1. Primary Cognitive & Behavioral Indicators (Top Drivers)")
c1, c2, c3 = st.columns(3)
with c1:
    mmse = st.slider("MMSE Score (0–30, lower = impairment)", 0.0, 30.0, 24.0, 0.5)
    memory_complaints = st.selectbox("Memory Complaints", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
with c2:
    functional_assessment = st.slider("Functional Assessment (0–10, lower = impairment)", 0.0, 10.0, 7.0, 0.5)
    behavioral_problems = st.selectbox("Behavioral Problems", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
with c3:
    adl = st.slider("ADL Score (0–10, lower = impairment)", 0.0, 10.0, 7.0, 0.5)
    confusion = st.selectbox("Confusion Symptoms", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

with st.expander("2. Optional Demographics, Vitals & Medical History (Clinical Baseline Defaults)"):
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        age = st.number_input("Age (60–90)", 60, 90, 75)
        gender = st.selectbox("Gender", [0, 1], format_func=lambda x: "Female (1)" if x == 1 else "Male (0)")
        ethnicity = st.selectbox("Ethnicity (0–3)", [0, 1, 2, 3], index=0)
        education = st.selectbox("Education Level (0–3)", [0, 1, 2, 3], index=1)
        bmi = st.number_input("BMI", 15.0, 40.0, 27.5, 0.5)
        smoking = st.selectbox("Smoking", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    with d2:
        alcohol = st.slider("Alcohol Consumption (units/wk)", 0.0, 20.0, 5.0, 0.5)
        physical_activity = st.slider("Physical Activity (hrs/wk)", 0.0, 10.0, 5.0, 0.5)
        diet_quality = st.slider("Diet Quality (0–10)", 0.0, 10.0, 5.0, 0.5)
        sleep_quality = st.slider("Sleep Quality (4–10)", 4.0, 10.0, 7.0, 0.5)
        family_history = st.selectbox("Family History of Alzheimer's", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        cardiovascular = st.selectbox("Cardiovascular Disease", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    with d3:
        diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        depression = st.selectbox("Depression", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        head_injury = st.selectbox("Head Injury History", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        systolic_bp = st.number_input("Systolic BP (mmHg)", 90, 180, 134)
        diastolic_bp = st.number_input("Diastolic BP (mmHg)", 60, 120, 90)
    with d4:
        chol_total = st.number_input("Total Cholesterol (mg/dL)", 150.0, 300.0, 225.0, 1.0)
        chol_ldl = st.number_input("LDL Cholesterol (mg/dL)", 50.0, 200.0, 124.0, 1.0)
        chol_hdl = st.number_input("HDL Cholesterol (mg/dL)", 20.0, 100.0, 60.0, 1.0)
        chol_trig = st.number_input("Triglycerides (mg/dL)", 50.0, 400.0, 228.0, 1.0)
        disorientation = st.selectbox("Disorientation", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        personality_changes = st.selectbox("Personality Changes", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        difficulty_tasks = st.selectbox("Difficulty Completing Tasks", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        forgetfulness = st.selectbox("Forgetfulness", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

input_df = pd.DataFrame([{
    "Age": age, "Gender": gender, "Ethnicity": ethnicity, "EducationLevel": education,
    "BMI": bmi, "Smoking": smoking, "AlcoholConsumption": alcohol, "PhysicalActivity": physical_activity,
    "DietQuality": diet_quality, "SleepQuality": sleep_quality, "FamilyHistoryAlzheimers": family_history,
    "CardiovascularDisease": cardiovascular, "Diabetes": diabetes, "Depression": depression,
    "HeadInjury": head_injury, "Hypertension": hypertension, "SystolicBP": systolic_bp,
    "DiastolicBP": diastolic_bp, "CholesterolTotal": chol_total, "CholesterolLDL": chol_ldl,
    "CholesterolHDL": chol_hdl, "CholesterolTriglycerides": chol_trig, "MMSE": mmse,
    "FunctionalAssessment": functional_assessment, "MemoryComplaints": memory_complaints,
    "BehavioralProblems": behavioral_problems, "ADL": adl, "Confusion": confusion,
    "Disorientation": disorientation, "PersonalityChanges": personality_changes,
    "DifficultyCompletingTasks": difficulty_tasks, "Forgetfulness": forgetfulness
}])

if st.button("🔍 Run Alzheimer's Risk Screening", type="primary", use_container_width=True):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    st.divider()
    if pred == 1:
        st.error(f"### ⚠️ Elevated Risk Detected — Estimated Probability: **{prob:.1%}**")
        st.write("**Action:** Recommend early neurological evaluation and full cognitive assessment.")
    else:
        st.success(f"### ✅ Low Risk Profile — Estimated Probability: **{prob:.1%}**")
        st.write("**Action:** Routine annual follow-up and healthy lifestyle monitoring.")
