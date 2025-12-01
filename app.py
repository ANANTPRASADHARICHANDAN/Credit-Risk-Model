# 1 Good(Lower Risk)   0 Bad(Higher Risk)


import streamlit as st
import pandas as pd
import joblib

# Load trained XGBoost model
model = joblib.load("best_xgb_model.pkl")

# Load all encoders (must match what you saved during training)
encoders = {
    col: joblib.load(f"{col}_encoder.pkl")
    for col in ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
}

st.title("Credit Risk Prediction App")
st.write("Enter the details below to predict credit risk.")

# -----------------------------
# Input Fields
# -----------------------------

age = st.number_input("Age", min_value=18, max_value=100, value=30)

sex = st.selectbox("Sex", options=encoders["Sex"].classes_)

job = st.number_input("Job (0–3)", min_value=0, max_value=3, value=1)

housing = st.selectbox("Housing", options=encoders["Housing"].classes_)

saving_account = st.selectbox(
    "Saving accounts", 
    options=encoders["Saving accounts"].classes_
)

checking_account = st.selectbox(
    "Checking account", 
    options=encoders["Checking account"].classes_
)

purpose = st.selectbox(
    "Purpose",
    options=encoders["Purpose"].classes_
)

credit_amount = st.number_input(
    "Credit amount",
    min_value=100,
    max_value=100000,
    value=1000
)

duration = st.number_input(
    "Duration (months)",
    min_value=1,
    max_value=60,
    value=12
)

# -----------------------------
# Prepare Input DataFrame
# FEATURE ORDER MUST MATCH TRAINING
# -----------------------------

input_data = pd.DataFrame({
    "Age": [age],
    "Sex": [encoders["Sex"].transform([sex])[0]],
    "Job": [job],
    "Housing": [encoders["Housing"].transform([housing])[0]],
    "Saving accounts": [encoders["Saving accounts"].transform([saving_account])[0]],
    "Checking account": [encoders["Checking account"].transform([checking_account])[0]],
    "Purpose": [encoders["Purpose"].transform([purpose])[0]],  # REQUIRED
    "Credit amount": [credit_amount],
    "Duration": [duration],
})

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict"):
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        risk = '<span style="color: green; font-weight: bold;">Good (Lower Risk)</span>'
    else:
        risk = '<span style="color: red; font-weight: bold;">Bad (Higher Risk)</span>'

    st.markdown(f"Predicted Credit Risk: {risk}", unsafe_allow_html=True)
