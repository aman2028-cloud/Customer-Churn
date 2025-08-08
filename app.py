import streamlit as st
import pandas as pd
import pickle

with open("_model_main.pkl", "rb") as f:
    model_data = pickle.load(f)

loaded_model =model_data['model']
loaded_encoders = model_data['encoders']
loaded_features = model_data['features_names']

# App title
st.title("Customer Churn Prediction App")
st.write("Fill in the customer details to predict churn.")

# Input form
with st.form("churn_form"):
    gender = st.selectbox("Gender", ["Female", "Male"], index=0)
    SeniorCitizen = st.selectbox("Senior Citizen (0 = No, 1 = Yes)", [0, 1], index=0)
    Partner = st.selectbox("Partner", ["Yes", "No"], index=0)
    Dependents = st.selectbox("Dependents", ["Yes", "No"], index=1)
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=1)
    PhoneService = st.selectbox("Phone Service", ["Yes", "No"], index=1)
    MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"], index=2)
    InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], index=0)
    OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"], index=1)
    OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"], index=0)
    DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"], index=1)
    TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"], index=1)
    StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"], index=1)
    StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"], index=1)
    Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=0)
    PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"], index=0)
    PaymentMethod = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        index=0
    )
    MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, max_value=1000.0, value=29.85)
    TotalCharges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=29.85)

    submitted = st.form_submit_button("Predict")

# On submit
if submitted:
    # Create DataFrame from user inputs
    input_df = pd.DataFrame({
        'gender': [gender],
        'SeniorCitizen': [SeniorCitizen],
        'Partner': [Partner],
        'Dependents': [Dependents],
        'tenure': [tenure],
        'PhoneService': [PhoneService],
        'MultipleLines': [MultipleLines],
        'InternetService': [InternetService],
        'OnlineSecurity': [OnlineSecurity],
        'OnlineBackup': [OnlineBackup],
        'DeviceProtection': [DeviceProtection],
        'TechSupport': [TechSupport],
        'StreamingTV': [StreamingTV],
        'StreamingMovies': [StreamingMovies],
        'Contract': [Contract],
        'PaperlessBilling': [PaperlessBilling],
        'PaymentMethod': [PaymentMethod],
        'MonthlyCharges': [MonthlyCharges],
        'TotalCharges': [TotalCharges]
    })

    # Apply the same encoding as during training
    for col in loaded_features:
        if col in loaded_encoders:
            input_df[col] = input_df[col].apply(
                lambda x: loaded_encoders[col].transform([x])[0]
                if x in loaded_encoders[col].classes_ else -1
            )

    # Make prediction
    prediction = loaded_model.predict(input_df[loaded_features])

    # Display result
    if prediction[0] == 1:
        st.error("🚨 The model predicts this customer will CHURN.")
    else:
        st.success("✅ The model predicts this customer will NOT churn.")
