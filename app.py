import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# ----------------- LOAD SAVED ARTIFACTS -----------------
MODEL_PATH = "model/churn_model.pkl"
SCALER_PATH = "model/scaler.pkl"
ENCODER_PATH = "model/label_encoders.pkl"
FEATURE_PATH = "model/feature_names.pkl"

@st.cache_resource
def safe_load(path):
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"⚠️ Error loading {path}: {e}")
        st.stop()

model = safe_load(MODEL_PATH)
scaler = safe_load(SCALER_PATH)
label_encoders = safe_load(ENCODER_PATH)
model_features = joblib.load(FEATURE_PATH) if os.path.exists(FEATURE_PATH) else list(label_encoders.keys())

# ----------------- PAGE CONFIG -----------------
st.set_page_config(page_title="Customer Churn Predictor", page_icon="💡", layout="wide")
st.title("💡 Customer Churn Prediction Dashboard")

# ----------------- TABS -----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Single Prediction",
    "📦 Bulk Prediction",
    "📊 Insights",
    "🔁 Retrain Model"
])

# ---------------- TAB 1: SINGLE PREDICTION ----------------
with tab1:
    st.subheader("🏠 Single Customer Prediction")

    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", 0, 72, 10)
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

    with col2:
        DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0)
        TotalCharges = st.number_input("Total Charges ($)", min_value=0.0, value=2000.0)

    if st.button("🔍 Predict Churn"):
        input_dict = {
            "gender": gender,
            "SeniorCitizen": SeniorCitizen,
            "Partner": Partner,
            "Dependents": Dependents,
            "tenure": tenure,
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges,
        }

        df = pd.DataFrame([input_dict])
        for col, le in label_encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))

        scaled_input = scaler.transform(df)
        pred = model.predict(scaled_input)[0]
        prob = model.predict_proba(scaled_input)[0][1]

        st.success(f"🎯 Prediction: {'Churn' if pred == 1 else 'No Churn'} (Probability: {prob:.2%})")

# ---------------- TAB 2: BULK PREDICTION ----------------
with tab2:
    st.subheader("📦 Bulk Prediction from CSV")

    # CSV Template
    sample_rows = [
        {col: (label_encoders[col].classes_[0] if col in label_encoders else 0) for col in model_features}
        for _ in range(3)
    ]
    template_df = pd.DataFrame(sample_rows)
    csv_template = template_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Sample CSV Template",
        data=csv_template,
        file_name="churn_bulk_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("📤 Upload CSV for Bulk Prediction", type=["csv"])
    if uploaded_file:
        try:
            bulk_df = pd.read_csv(uploaded_file)
            st.write("✅ File uploaded successfully! Preview:")
            st.dataframe(bulk_df.head())

            for col in model_features:
                if col not in bulk_df.columns:
                    bulk_df[col] = 0

            for col, le in label_encoders.items():
                if col in bulk_df.columns:
                    bulk_df[col] = bulk_df[col].astype(str)
                    bulk_df[col] = bulk_df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                    bulk_df[col] = le.transform(bulk_df[col])

            scaled_bulk = scaler.transform(bulk_df[model_features])
            preds = model.predict(scaled_bulk)
            probs = model.predict_proba(scaled_bulk)[:, 1]

            result_df = bulk_df.copy()
            result_df["Churn_Pred"] = ["Yes" if p == 1 else "No" for p in preds]
            result_df["Churn_Prob"] = (probs * 100).round(2)

            st.success("🎯 Bulk predictions completed successfully!")
            st.dataframe(result_df.head())

            csv_out = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("💾 Download Predictions CSV", csv_out, "bulk_predictions.csv", "text/csv")

        except Exception as e:
            st.error(f"❌ Error processing file: {e}")

# ---------------- TAB 3: INSIGHTS ----------------
with tab3:
    st.subheader("📊 Model Insights")

    try:
        importances = model.feature_importances_
        feature_names = model_features
        feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        feat_df = feat_df.sort_values(by="Importance", ascending=False)
        st.bar_chart(feat_df.set_index("Feature"))
    except Exception as e:
        st.warning(f"Feature importance not available: {e}")

# ---------------- TAB 4: RETRAIN ----------------
with tab4:
    st.subheader("🔁 Retrain Model")
    retrain_file = st.file_uploader("Upload new dataset for retraining", type=["csv"])
    if retrain_file:
        try:
            new_data = pd.read_csv(retrain_file)
            st.dataframe(new_data.head())
            st.info("Retraining logic will be added here.")
        except Exception as e:
            st.error(f"❌ Error loading dataset: {e}")
