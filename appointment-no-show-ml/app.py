import pandas as pd
import streamlit as st
from src.config import DEFAULT_THRESHOLD
from src.inference import load_metadata, predict_no_show

st.set_page_config(page_title="Appointment No-Show Risk", page_icon="📅")
st.title("Appointment No-Show Risk")
st.caption("Decision-support prototype using synthetic development data")
st.warning(
    "Not clinically validated. Use scores only to support respectful outreach, "
    "never to deny or deprioritise care."
)

try:
    threshold = float(load_metadata().get("threshold", DEFAULT_THRESHOLD))
except Exception:
    threshold = DEFAULT_THRESHOLD

st.subheader("Assess an upcoming appointment")
st.write("Enter data that would be available seven days before the appointment.")

with st.form("appointment_form"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Patient age", 0, 120, 35)
        sex = st.selectbox("Sex", ["Female", "Male"])
        facility = st.selectbox("Facility", ["Central Clinic", "North Clinic", "South Clinic", "Rural Clinic"])
        service_type = st.selectbox("Service type", ["General OPD", "Maternal Health", "HIV Care", "Chronic Care", "Child Health"])
        appointment_type = st.selectbox("Appointment type", ["Routine", "Follow-up", "New Visit"])
        area = st.selectbox("Area", ["Urban", "Peri-urban", "Rural"])
    with right:
        appointment_date = st.date_input("Appointment date")
        appointment_hour = st.selectbox("Appointment hour", [8, 9, 10, 11, 12, 13, 14, 15])
        booking_lead_days = st.number_input("Booking lead days", 7, 365, 14)
        transport_access = st.selectbox("Transport access", ["Reliable", "Sometimes difficult", "Difficult"])
        phone_contactable = st.selectbox("Contactable by phone?", ["Yes", "No"])

    st.markdown("**Appointment history (known at prediction time)**")
    c1, c2 = st.columns(2)
    with c1:
        prior_appointment_count = st.number_input("Previous eligible appointments", 0, 100, 2)
        prior_no_show_count = st.number_input("Previous no-shows", 0, 100, 0)
        prior_cancellation_count = st.number_input("Previous cancellations/reschedules", 0, 100, 0)
    with c2:
        prior_no_show_rate = st.number_input("Historical no-show rate", 0.0, 1.0, 0.0, .05)
        prior_attendance_rate = st.number_input("Historical attendance rate", 0.0, 1.0, 1.0, .05)
        days_since_last_attended = st.number_input("Days since last attended visit", 0, 2000, 90)

    submitted = st.form_submit_button("Estimate no-show risk")

if submitted:
    record = {
        "appointment_datetime": pd.Timestamp(
            year=appointment_date.year, month=appointment_date.month,
            day=appointment_date.day, hour=int(appointment_hour)
        ).isoformat(),
        "age": age, "sex": sex, "facility": facility, "service_type": service_type,
        "appointment_type": appointment_type, "area": area,
        "transport_access": transport_access, "phone_contactable": phone_contactable,
        "booking_lead_days": booking_lead_days,
        "prior_appointment_count": prior_appointment_count,
        "prior_no_show_count": prior_no_show_count,
        "prior_no_show_rate": prior_no_show_rate,
        "prior_attendance_rate": prior_attendance_rate,
        "prior_cancellation_count": prior_cancellation_count,
        "days_since_last_attended": days_since_last_attended,
    }
    try:
        result = predict_no_show(record, threshold=threshold)
        st.metric("Estimated no-show probability", f"{result['no_show_probability']:.1%}")
        st.write(f"**Risk band:** {result['risk_band']}")
        st.write("**Classification:** " + (
            "Likely no-show at configured threshold" if result["predicted_no_show"]
            else "Not classified as likely no-show"
        ))
        st.write(result["interpretation"])
        st.markdown("**Indicators to review**")
        for signal in result["risk_signals"]:
            st.write(f"- {signal}")
        st.caption("Indicators are simple heuristics, not causal explanations or SHAP values.")
    except FileNotFoundError as exc:
        st.error(str(exc))

st.divider()
st.subheader("CSV upload")
st.info("Placeholder only: batch prediction is not implemented. This currently previews the uploaded file.")
uploaded = st.file_uploader("Upload CSV (preview only)", type=["csv"])
if uploaded:
    try:
        st.dataframe(pd.read_csv(uploaded).head(10), use_container_width=True)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
