import streamlit as st
import pandas as pd
import joblib
import json

# Page Configuration
st.set_page_config(
    page_title="E-Commerce Churn Predictor",
    page_icon="📊",
    layout="centered"
)

# Load saved artifacts
@st.cache_resource
def load_assets():
    model = joblib.load('churn_model.pkl')
    with open('feature_columns.json', 'r') as f:
        feature_cols = json.load(f)
    return model, feature_cols

model, feature_columns = load_assets()

# UI Header
st.title("📊 E-Commerce Customer Churn Predictor")
st.write("Fill in customer details to evaluate churn risk in real time.")
st.markdown("---")

# User Input Form
st.header("Customer Information")

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=12)
    warehouse_dist = st.number_input("Warehouse to Home (KM)", min_value=1, max_value=200, value=10)
    days_since_order = st.number_input("Days Since Last Order", min_value=0, max_value=365, value=5)
    satisfaction = st.slider("Satisfaction Score (1-5)", min_value=1, max_value=5, value=3)

with col2:
    complain = st.selectbox("Has Filed Complaint?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    devices = st.number_input("Devices Registered", min_value=1, max_value=10, value=2)
    addresses = st.number_input("Number of Addresses", min_value=1, max_value=20, value=1)
    cashback = st.number_input("Cashback Amount ($)", min_value=0.0, max_value=1000.0, value=150.0)

# Prediction Logic
st.markdown("---")
if st.button("Predict Churn Risk", use_container_width=True):
    # 1. Create a zero-filled DataFrame with exact feature columns
    input_data = pd.DataFrame(0, index=[0], columns=feature_columns)

    # 2. Assign values for matching numerical/binary columns
    mapping = {
        'Tenure': tenure,
        'WarehouseToHome': warehouse_dist,
        'DaySinceLastOrder': days_since_order,
        'SatisfactionScore': satisfaction,
        'Complain': complain,
        'NumberOfDeviceRegistered': devices,
        'NumberOfAddress': addresses,
        'CashbackAmount': cashback
    }

    for col, val in mapping.items():
        if col in input_data.columns:
            input_data[col] = val

    # 3. Model Prediction
    prediction = model.predict(input_data)[0]
    churn_prob = model.predict_proba(input_data)[0][1] * 100

    # 4. Display Results
    if prediction == 1:
        st.error(f"⚠️ **High Churn Risk!**\n\nProbability: **{churn_prob:.1f}%**")
        st.info("💡 **Recommendation:** Consider sending a special retention discount or personalized outreach.")
    else:
        st.success(f"✅ **Customer Likely to Stay!**\n\nChurn Probability: **{churn_prob:.1f}%**")