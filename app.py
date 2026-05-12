import streamlit as st
import joblib
import pandas as pd

# Load the trained pipeline
model = joblib.load('churn_model.pkl')

# App title
st.title("Customer Churn Predictor")
st.markdown("Enter customer details below to predict whether they are likely to churn.")
st.markdown("---")

# Input fields
st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18, 119, 65)
    total_charges = st.slider("Total Charges ($)", 18, 8684, 1000)
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])

with col2:
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])

st.markdown("---")
st.subheader("Billing Information")

col3, col4 = st.columns(2)

with col3:
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

with col4:
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method", [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check"
    ])

st.markdown("---")

# Build input dataframe matching training features
def build_input(tenure, monthly_charges, total_charges, senior_citizen, partner,
                dependents, phone_service, multiple_lines, internet_service,
                online_security, online_backup, device_protection, tech_support,
                streaming_tv, streaming_movies, contract, paperless_billing, payment_method):

    data = {
        'SeniorCitizen': [1 if senior_citizen == "Yes" else 0],
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'gender_Male': [0],  # neutral default
        'Partner_Yes': [1 if partner == "Yes" else 0],
        'Dependents_Yes': [1 if dependents == "Yes" else 0],
        'PhoneService_Yes': [1 if phone_service == "Yes" else 0],
        'MultipleLines_No phone service': [1 if multiple_lines == "No phone service" else 0],
        'MultipleLines_Yes': [1 if multiple_lines == "Yes" else 0],
        'InternetService_Fiber optic': [1 if internet_service == "Fiber optic" else 0],
        'InternetService_No': [1 if internet_service == "No" else 0],
        'OnlineSecurity_No internet service': [1 if online_security == "No internet service" else 0],
        'OnlineSecurity_Yes': [1 if online_security == "Yes" else 0],
        'OnlineBackup_No internet service': [1 if online_backup == "No internet service" else 0],
        'OnlineBackup_Yes': [1 if online_backup == "Yes" else 0],
        'DeviceProtection_No internet service': [1 if device_protection == "No internet service" else 0],
        'DeviceProtection_Yes': [1 if device_protection == "Yes" else 0],
        'TechSupport_No internet service': [1 if tech_support == "No internet service" else 0],
        'TechSupport_Yes': [1 if tech_support == "Yes" else 0],
        'StreamingTV_No internet service': [1 if streaming_tv == "No internet service" else 0],
        'StreamingTV_Yes': [1 if streaming_tv == "Yes" else 0],
        'StreamingMovies_No internet service': [1 if streaming_movies == "No internet service" else 0],
        'StreamingMovies_Yes': [1 if streaming_movies == "Yes" else 0],
        'Contract_One year': [1 if contract == "One year" else 0],
        'Contract_Two year': [1 if contract == "Two year" else 0],
        'PaperlessBilling_Yes': [1 if paperless_billing == "Yes" else 0],
        'PaymentMethod_Credit card (automatic)': [1 if payment_method == "Credit card (automatic)" else 0],
        'PaymentMethod_Electronic check': [1 if payment_method == "Electronic check" else 0],
        'PaymentMethod_Mailed check': [1 if payment_method == "Mailed check" else 0],
    }
    return pd.DataFrame(data)

st.info("💡 **Tip:** Total Charges should roughly equal Tenure x Monthly Charges. Example: 12 months x $65/month = $780 total.")

# Predict button
if st.button("Predict Churn"):
    input_df = build_input(
        tenure, monthly_charges, total_charges, senior_citizen, partner,
        dependents, phone_service, multiple_lines, internet_service,
        online_security, online_backup, device_protection, tech_support,
        streaming_tv, streaming_movies, contract, paperless_billing, payment_method
    )

    probability = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]

    st.markdown("---")
    st.subheader("Prediction Result")

    if probability < 0.4:
        st.success(f"✅ Low Risk — Churn Probability: {probability:.1%}")
        st.markdown("This customer is unlikely to churn. No immediate action needed.")
    elif probability < 0.7:
        st.warning(f"⚠️ Medium Risk — Churn Probability: {probability:.1%}")
        st.markdown("This customer may churn. Consider a proactive retention offer.")
    else:
        st.error(f"🚨 High Risk — Churn Probability: {probability:.1%}")
        st.markdown("This customer is very likely to churn. Immediate intervention recommended.")

    st.markdown("---")
    st.subheader("Key Risk Factors")
    st.markdown(f"- **Contract:** {contract}")
    st.markdown(f"- **Tenure:** {tenure} months")
    st.markdown(f"- **Internet Service:** {internet_service}")
    st.markdown(f"- **Payment Method:** {payment_method}")
    st.markdown(f"- **Monthly Charges:** ${monthly_charges}")