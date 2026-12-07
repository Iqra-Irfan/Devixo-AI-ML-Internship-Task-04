
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------------------------
# 1. Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------
# 2. Load Trained Model
# ---------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/best_churn_model.joblib")

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model not found! Please train and save "
        "the model in the models folder."
    )
    st.stop()

# ---------------------------------
# 3. Application Heading
# ---------------------------------

st.title("📊 Customer Churn Prediction System")

st.write(
    "Enter customer details below to predict "
    "whether a customer is likely to leave the company."
)

st.divider()

# ---------------------------------
# 4. Customer Input Form
# ---------------------------------

with st.form("customer_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Partner", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents", ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

    with col2:
        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.subheader("Account Information")

    col4, col5 = st.columns(2)

    with col4:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    with col5:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.subheader("Billing Information")

    col6, col7 = st.columns(2)

    with col6:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0
        )

    with col7:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

# ---------------------------------
# 5. Data Processing
# ---------------------------------

if submitted:

    # Create input DataFrame
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # Convert numeric columns
    input_data["TotalCharges"] = pd.to_numeric(
        input_data["TotalCharges"],
        errors="coerce"
    )

    # Feature Engineering

    input_data["AverageMonthlySpend"] = np.where(
        input_data["tenure"] > 0,
        input_data["TotalCharges"] / input_data["tenure"],
        0
    )

    input_data["TenureGroup"] = pd.cut(
        input_data["tenure"],
        bins=[-1, 12, 36, 72],
        labels=["New", "Medium", "Long-term"]
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    input_data["TotalServices"] = (
        input_data[service_columns] == "Yes"
    ).sum(axis=1)

    # ---------------------------------
    # 6. Generate Prediction
    # ---------------------------------

    try:
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        churn_index = list(model.classes_).index(1)

        churn_probability = probabilities[churn_index] * 100

        retention_probability = 100 - churn_probability

        # ---------------------------------
        # 7. Display Results
        # ---------------------------------

        st.divider()
        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            if prediction == 1:
                st.error("⚠️ Customer is likely to Churn")
            else:
                st.success("✅ Customer is likely to Stay")

        with result_col2:
            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )

        # Probability visualization

        st.write("### Prediction Probability")

        st.progress(
            float(churn_probability / 100)
        )

        st.write(
            f"Churn: {churn_probability:.2f}%"
        )

        st.write(
            f"Retention: {retention_probability:.2f}%"
        )

        # ---------------------------------
        # 8. Business Recommendation
        # ---------------------------------

        st.subheader("Business Recommendation")

        if prediction == 1:

            st.warning(
                "This customer has been classified as "
                "likely to churn. Consider offering "
                "personalized discounts, better support, "
                "or loyalty rewards."
            )

        else:

            st.success(
                "This customer has been classified as "
                "likely to stay. Continue providing "
                "quality services and customer support."
            )

        # Show submitted customer information

        with st.expander("View Customer Information"):
            st.dataframe(
                input_data,
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")
