import streamlit as st
import pickle
import pandas as pd

# Load model and columns
model = pickle.load(open('churn_model.pkl', 'rb'))
model_columns = pickle.load(open('model_columns.pkl', 'rb'))

# Title
st.title("💡 Customer Churn Prediction System")
st.markdown("### Enter customer details below:")

# ---------------- INPUT SECTION ----------------
st.subheader("Customer Information")

gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Has Partner", ["Yes", "No"])
dependents = st.selectbox("Has Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0)
total_charges = st.number_input("Total Charges", min_value=0.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# ---------------- DATA PREPARATION ----------------
input_dict = {
    'tenure': tenure,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'SeniorCitizen': senior
}

# Encoding categorical variables
input_dict['gender_Male'] = 1 if gender == "Male" else 0
input_dict['Partner_Yes'] = 1 if partner == "Yes" else 0
input_dict['Dependents_Yes'] = 1 if dependents == "Yes" else 0

input_dict['Contract_One year'] = 1 if contract == "One year" else 0
input_dict['Contract_Two year'] = 1 if contract == "Two year" else 0

input_dict['InternetService_Fiber optic'] = 1 if internet == "Fiber optic" else 0
input_dict['InternetService_No'] = 1 if internet == "No" else 0

# Convert to DataFrame
input_df = pd.DataFrame([input_dict])

# Add missing columns
for col in model_columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Ensure correct column order
input_df = input_df[model_columns]

# ---------------- PREDICTION ----------------
if st.button("Predict"):

    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    if prediction[0] == 1:
        st.error(f"Customer will churn ❌ (Confidence: {probability[0][1]*100:.2f}%)")
        st.write("⚠️ This customer is likely to leave. Consider retention strategies.")
    else:
        st.success(f"Customer will not churn ✅ (Confidence: {probability[0][0]*100:.2f}%)")
        st.write("✅ This customer is likely to stay.")