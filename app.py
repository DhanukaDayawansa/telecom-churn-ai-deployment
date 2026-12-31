
import json
import os

from datetime import datetime, timezone

import streamlit as st

from src.integrated_inference import (
    IntegratedInferenceService,
    AzureInferenceError,
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Telecom Retention Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# PROFESSIONAL DASHBOARD STYLING
# ==========================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f4f7fb;
        color: #172b4d;
    }

    [data-testid="stSidebar"] {
        background-color: #eaf0f8;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    .dashboard-header {
        background: linear-gradient(
            120deg, #10233f, #174c82
        );
        padding: 30px;
        border-radius: 14px;
        color: white;
        margin-bottom: 25px;
    }

    .dashboard-header h1 {
        color: white;
        margin: 0;
        font-size: 32px;
    }

    .dashboard-header p {
        color: #dbeafe;
        margin-top: 10px;
        margin-bottom: 0;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 20px;
        border: 1px solid #dce4ee;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #17365d;
    }

    .stButton > button {
        background-color: #174c82;
        color: white;
        border-radius: 8px;
        font-weight: 600;
        min-height: 45px;
    }

    .stButton > button:hover {
        background-color: #2166a5;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "inference_result" not in st.session_state:
    st.session_state.inference_result = None

if "execution_timestamp" not in st.session_state:
    st.session_state.execution_timestamp = None


# ==========================================================
# DASHBOARD HEADER
# ==========================================================

st.markdown(
    """
    <div class="dashboard-header">
        <h1>Telecom Retention Intelligence</h1>
        <p>
            Predictive Machine Learning |
            Generative AI |
            Intelligent Customer Decision Support
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("System Control")

    st.caption(
        "Applied AI Deployment Project"
    )

    st.divider()

    st.subheader("Cloud Services")

    azure_configured = bool(
        os.getenv("AZURE_ML_ENDPOINT_URL", "").strip()
        and os.getenv("AZURE_ML_ENDPOINT_KEY", "").strip()
    )

    gemini_configured = bool(
        os.getenv("GEMINI_API_KEY", "").strip()
    )

    if azure_configured:
        st.success("Azure ML credentials configured")
    else:
        st.error("Azure ML credentials missing")

    if gemini_configured:
        st.success("Gemini credentials configured")
    else:
        st.warning("Gemini credentials missing")

    st.caption(
        "Credential availability does not establish "
        "live service availability."
    )

    st.divider()

    st.subheader("Execution Mode")

    execution_mode = st.radio(
        "Select inference mode",
        [
            "Live AI inference",
            "Simulate foundation model failure",
        ],
    )

    force_fallback = (
        execution_mode
        == "Simulate foundation model failure"
    )

    if force_fallback:
        st.warning(
            "Azure ML remains active. Gemini generation "
            "will be bypassed to demonstrate fallback."
        )

    st.divider()

    st.subheader("Deployed Technologies")

    st.markdown(
        """
        **ML Platform:** Microsoft Azure ML

        **Algorithm:** Gradient Boosting

        **Model Version:** 2

        **Foundation Model:** Gemini 3.5 Flash-Lite

        **Frontend:** Streamlit

        **Backend:** Python

        **Validation:** Pydantic
        """
    )

    st.divider()

    st.caption(
        "Academic prototype. Use synthetic customer "
        "profiles only."
    )


# ==========================================================
# CUSTOMER INPUT FORM
# ==========================================================

st.header("Customer Profile")

st.caption(
    "Enter customer characteristics to obtain a live "
    "churn prediction and AI-assisted retention recommendations."
)

with st.form("customer_profile_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
        )

        senior_citizen = st.selectbox(
            "Senior citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x else "No",
        )

    with col2:

        partner = st.selectbox(
            "Partner",
            ["No", "Yes"],
        )

        dependents = st.selectbox(
            "Dependents",
            ["No", "Yes"],
        )

    with col3:

        tenure = st.number_input(
            "Customer tenure (months)",
            min_value=0,
            max_value=1200,
            value=2,
            step=1,
        )

    st.divider()

    st.subheader("Telecommunication Services")

    col1, col2, col3 = st.columns(3)

    with col1:

        phone_service = st.selectbox(
            "Phone service",
            ["Yes", "No"],
        )

        multiple_lines = st.selectbox(
            "Multiple lines",
            ["No", "Yes", "No phone service"],
        )

        internet_service = st.selectbox(
            "Internet service",
            ["Fiber optic", "DSL", "No"],
        )

    with col2:

        online_security = st.selectbox(
            "Online security",
            ["No", "Yes", "No internet service"],
        )

        online_backup = st.selectbox(
            "Online backup",
            ["No", "Yes", "No internet service"],
        )

        device_protection = st.selectbox(
            "Device protection",
            ["No", "Yes", "No internet service"],
        )

    with col3:

        tech_support = st.selectbox(
            "Technical support",
            ["No", "Yes", "No internet service"],
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"],
        )

        streaming_movies = st.selectbox(
            "Streaming movies",
            ["Yes", "No", "No internet service"],
        )

    st.divider()

    st.subheader("Contract and Billing Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        contract = st.selectbox(
            "Contract type",
            [
                "Month-to-month",
                "One year",
                "Two year",
            ],
        )

        paperless_billing = st.selectbox(
            "Paperless billing",
            ["Yes", "No"],
        )

    with col2:

        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        monthly_charges = st.number_input(
            "Monthly charges",
            min_value=0.0,
            max_value=10000.0,
            value=95.50,
            step=0.50,
        )

    with col3:

        total_charges = st.number_input(
            "Total charges",
            min_value=0.0,
            max_value=1000000.0,
            value=191.00,
            step=1.00,
        )

    st.divider()

    submitted = st.form_submit_button(
        "Analyze Customer Churn",
        use_container_width=True,
        type="primary",
    )


# ==========================================================
# LIVE BACKEND EXECUTION
# ==========================================================

if submitted:

    # Clear previous results before a new execution.
    st.session_state.inference_result = None
    st.session_state.execution_timestamp = None

    # Ensure consistent telecommunications service inputs.
    if phone_service == "No":
        multiple_lines = "No phone service"

    elif multiple_lines == "No phone service":
        multiple_lines = "No"

    if internet_service == "No":

        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"

    else:

        if online_security == "No internet service":
            online_security = "No"

        if online_backup == "No internet service":
            online_backup = "No"

        if device_protection == "No internet service":
            device_protection = "No"

        if tech_support == "No internet service":
            tech_support = "No"

        if streaming_tv == "No internet service":
            streaming_tv = "No"

        if streaming_movies == "No internet service":
            streaming_movies = "No"

    customer = {
        "gender": gender,
        "SeniorCitizen": int(senior_citizen),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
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
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    if not azure_configured:

        st.error(
            "Azure ML credentials are not configured. "
            "Configure the required environment variables "
            "before executing inference."
        )

    else:

        try:

            with st.spinner(
                "Executing live Azure ML inference "
                "and retention recommendation service..."
            ):

                service = IntegratedInferenceService()

                result = service.predict_and_recommend(
                    customer=customer,
                    force_fallback=force_fallback,
                )

                st.session_state.inference_result = result

                st.session_state.execution_timestamp = (
                    datetime.now(timezone.utc).isoformat()
                )

        except AzureInferenceError as exc:

            st.error(
                "Azure ML inference could not be completed."
            )

            st.warning(str(exc))

        except Exception:

            st.error(
                "The integrated inference request could "
                "not be completed safely."
            )


# ==========================================================
# RESULTS DASHBOARD
# ==========================================================

result = st.session_state.inference_result

if result is not None:

    ml = result["machine_learning"]

    prediction = ml["prediction"]

    fm = result["foundation_model"]

    recommendations = fm["result"]

    execution = result["execution"]

    churn_probability = prediction["churn_probability"]

    retention_probability = (
        prediction["retention_probability"]
    )

    risk_level = prediction["risk_level"]

    st.divider()

    st.header("Customer Churn Intelligence")

    if result["status"] == "success":

        st.success(
            "Live Azure ML and Gemini inference completed "
            "successfully."
        )

    elif result["status"] == "degraded":

        st.warning(
            "Azure ML inference succeeded. Validated "
            "rule-based fallback recommendations are displayed."
        )

    # ------------------------------------------------------
    # KEY PERFORMANCE INDICATORS
    # ------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Churn Probability",
        f"{churn_probability:.2%}",
    )

    col2.metric(
        "Retention Probability",
        f"{retention_probability:.2%}",
    )

    col3.metric(
        "Risk Classification",
        risk_level,
    )

    col4.metric(
        "Execution Time",
        f'{execution["total_response_time_seconds"]:.2f}s',
    )

    st.progress(
        float(churn_probability),
        text=f"Predicted churn risk: {churn_probability:.2%}",
    )

    if risk_level == "High":

        st.error(
            "HIGH RISK — Prioritize customer review."
        )

    elif risk_level == "Medium":

        st.warning(
            "MEDIUM RISK — Consider proactive engagement."
        )

    else:

        st.success(
            "LOW RISK — Continue routine engagement."
        )

    st.caption(
        "The probability is a model estimate, "
        "not proof of customer intent or causality."
    )

    # ------------------------------------------------------
    # RETENTION RECOMMENDATIONS
    # ------------------------------------------------------

    st.divider()

    st.header("Retention Recommendations")

    if fm["fallback_used"]:

        st.warning(
            "Recommendation source: Rule-based fallback"
        )

    else:

        st.info(
            "Recommendation source: Live Google Gemini"
        )

    st.write(recommendations["summary"])

    for index, action in enumerate(
        recommendations["recommendations"],
        start=1,
    ):

        with st.container(border=True):

            st.subheader(
                f"{index:02d}. {action['action']}"
            )

            col1, col2 = st.columns(2)

            with col1:

                priority = action["priority"]

                if priority == "High":
                    st.error("Priority: High")

                elif priority == "Medium":
                    st.warning("Priority: Medium")

                else:
                    st.success("Priority: Low")

            with col2:

                st.info(
                    f"Category: {action['category']}"
                )

            st.markdown("**Recommendation rationale**")

            st.write(action["rationale"])

            st.caption(
                "Human approval required"
            )

    st.warning(recommendations["disclaimer"])

    # ------------------------------------------------------
    # SYSTEM EXECUTION AND SECURITY
    # ------------------------------------------------------

    st.divider()

    st.header("System Execution and Security")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Machine Learning Service")

        st.success(
            "Authenticated Azure ML inference completed"
        )

        st.write(
            "Model:", ml["model_name"]
        )

        st.write(
            "Version:", ml["model_version"]
        )

        st.write(
            "Prediction:", prediction["prediction_label"]
        )

        st.write(
            "Inference latency:",
            f'{ml["response_time_seconds"]:.3f} seconds',
        )

    with col2:

        st.subheader("Foundation Model Service")

        if execution["foundation_model_used"]:

            st.success("Live foundation model used")

            st.write(
                "Provider:", fm["provider"]
            )

            st.write(
                "Model:", fm["model"]
            )

            st.write(
                "Generation attempts:",
                fm.get("attempts", "N/A"),
            )

        else:

            st.warning("Rule-based fallback activated")

            st.write(
                "Fallback reason:",
                fm.get("fallback_reason", "N/A"),
            )

        st.write(
            "Service latency:",
            f'{fm["response_time_seconds"]:.3f} seconds',
        )

    st.subheader("Safety Controls")

    col1, col2, col3 = st.columns(3)

    with col1:

        if execution["guardrails_passed"]:
            st.success("Output guardrails passed")
        else:
            st.error("Guardrail validation failed")

    with col2:

        st.success(
            "Minimized foundation model context"
        )

    with col3:

        st.warning(
            "Human review required"
        )

    # ------------------------------------------------------
    # TECHNICAL EVIDENCE
    # ------------------------------------------------------

    st.divider()

    st.header("Technical Evidence")

    with st.expander("View complete execution JSON"):

        st.json(result)

    st.download_button(
        label="Download Inference Results (JSON)",
        data=json.dumps(result, indent=4),
        file_name="telecom_inference_result.json",
        mime="application/json",
        use_container_width=True,
    )

    st.caption(
        "Execution timestamp (UTC): "
        f"{st.session_state.execution_timestamp}"
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "Telecom Retention Intelligence | "
    "Applied AI Deployment | "
    "Microsoft Azure ML + Google Gemini | "
    "Academic Decision-Support Prototype"
)
