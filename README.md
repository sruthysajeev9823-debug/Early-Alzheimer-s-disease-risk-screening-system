# 🧠 Early Alzheimer's Disease Risk Screening System
**Live Screening App:** https://early-alzheimer-s-disease-risk-screening-system.streamlit.app/
## Live Application Preview

![Early Alzheimer's Risk Screening App](images/streamlit_app.png)


An end-to-end Machine Learning classification and clinical decision-support screening application built to flag individuals at elevated risk of early-stage Alzheimer's disease using cognitive scores, functional assessments, symptoms, and patient health metrics.

## 📌 Problem Statement & Clinical Metric Priority
- **Objective:** Predict early Alzheimer's disease diagnosis (`0` = No Alzheimer's, `1` = Alzheimer's) across `2,149` patient records and `32` clinical/demographic features so primary care physicians and clinics can prioritize timely specialist evaluation.
- **Primary Evaluation Metric:** **Recall (Sensitivity)** alongside **F1-Score**, **Precision**, and **ROC-AUC**, because missing a true Alzheimer's patient (*False Negative*) delays critical early clinical intervention.

## 📊 Key Exploratory Data Analysis (EDA) Insights
- **Data Integrity:** `2,149` unique patient records with `0` missing values and `0` duplicate rows; dropped non-predictive identifier/constant columns (`PatientID`, `DoctorInCharge`).
- **Class Balance:** `64.6%` Negative (`1,389`) vs. `35.4%` Positive (`760`), handled using stratified `80/20` splitting (`train_test_split(..., stratify=y)`) and 5-fold `StratifiedKFold` cross-validation.
- **Top Diagnostic Drivers:** `FunctionalAssessment`, `ADL` (Activities of Daily Living), `MMSE` (Mini-Mental State Examination), `MemoryComplaints`, and `BehavioralProblems` showed the strongest separation between classes, while routine vitals/cholesterol showed near-zero linear correlation.

## 🤖 Model Comparison & Tuned Results

| Model | 5-Fold CV Recall | 5-Fold CV F1 | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting (Tuned)** | **0.9227** | — | — |
| Gradient Boosting (Default) | 0.9178 | 0.9227 | 0.9543 |
| Random Forest | 0.8980 | 0.9229 | 0.9528 |
| Logistic Regression (Baseline) | 0.8223 | 0.7657 | 0.9043 |
| SVM (RBF Kernel) | 0.7943 | 0.7582 | 0.8962 |

### Final Held-Out Test Set Performance (`X_test`, 430 Patients)
- **Test Accuracy:** `95.12%` (vs. `96.97%` Training Accuracy — strong generalization without overfitting)
- **Alzheimer's (`Class 1`) Recall:** `92.1%` (`140 / 152` positive cases detected; False Negatives reduced from `22` in baseline down to `12`)
- **Test Precision (`Class 1`):** `94.0%` | **Test F1-Score (`Class 1`):** `93.0%`
- **Test ROC-AUC:** `0.9483`

## 🗂️ Repository Structure
```text
├── data/
│   └── alzheimers_disease_data.csv       # Raw dataset (2,149 records)
├── images/
│   ├── target_distribution.png           # Class balance bar chart
│   ├── feature_correlations.png          # Feature correlations with Diagnosis
│   ├── cognitive_scores_by_diagnosis.png # Boxplots of MMSE, ADL, FunctionalAssessment
│   ├── vitals_demographics_boxplots.png  # Continuous vitals & lab outlier verification
│   ├── baseline_confusion_matrix.png     # Baseline Logistic Regression confusion matrix
│   ├── final_confusion_matrix.png        # Tuned Gradient Boosting confusion matrix
│   ├── feature_importance.png            # Top 10 feature importances
│   └── shap_summary.png                  # SHAP feature impact summary plot
├── models/
│   └── alzheimers_pipeline.joblib        # Saved leakage-free Scikit-Learn Pipeline
├── notebooks/
│   ├── 01_eda.ipynb                      # Exploratory data analysis & visual insights
│   └── 02_modeling.ipynb                 # Preprocessing, model comparison, tuning & evaluation
├── app.py                                # Interactive Streamlit risk screening application
├── requirements.txt                      # Python dependencies for deployment
└── README.md                             # Project documentation
```

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
