import pandas as pd
from src.features import build_model_features


def test_calendar_features():
    row = {
        "appointment_datetime": "2025-03-03T09:30:00",
        "age": 40, "booking_lead_days": 14, "sex": "Female",
        "facility": "Central Clinic", "service_type": "General OPD",
        "appointment_type": "Follow-up", "area": "Urban",
        "transport_access": "Reliable", "phone_contactable": "Yes",
        "prior_appointment_count": 2, "prior_no_show_count": 1,
        "prior_no_show_rate": .5, "prior_attendance_rate": .5,
        "prior_cancellation_count": 0, "days_since_last_attended": 60,
    }
    X = build_model_features(pd.DataFrame([row]))
    assert X.loc[0, "appointment_hour"] == 9
    assert X.loc[0, "appointment_day_of_week"] == 0
    assert X.loc[0, "appointment_month"] == 3
    assert X.loc[0, "is_weekend"] == 0
