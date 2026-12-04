"""Generate synthetic appointment records with patient history features."""

import numpy as np
import pandas as pd
from .config import DATA_PATH, PREDICTION_HORIZON_DAYS, RANDOM_STATE


def generate_synthetic_data(
    n_patients=3500,
    start_date="2023-01-01",
    end_date="2025-12-31",
    random_state=RANDOM_STATE,
):
    rng = np.random.default_rng(random_state)
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    records = []

    facilities = ["Central Clinic", "North Clinic", "South Clinic", "Rural Clinic"]
    services = ["General OPD", "Maternal Health", "HIV Care", "Chronic Care", "Child Health"]
    appointment_types = ["Routine", "Follow-up", "New Visit"]
    areas = ["Urban", "Peri-urban", "Rural"]
    transport_options = ["Reliable", "Sometimes difficult", "Difficult"]

    for patient_num in range(n_patients):
        patient_id = f"P{patient_num + 1:06d}"
        age = int(rng.integers(1, 86))
        sex = rng.choice(["Female", "Male"], p=[0.56, 0.44])
        area = rng.choice(areas, p=[0.28, 0.27, 0.45])
        transport = rng.choice(transport_options, p=[0.45, 0.35, 0.20])
        contactable = rng.choice(["Yes", "No"], p=[0.78, 0.22])
        n_appointments = int(rng.integers(2, 7))
        patient_effect = rng.normal(0, 0.55)
        appointment_date = start + pd.Timedelta(days=int(rng.integers(0, 90)))

        prior_count = prior_no_shows = prior_cancellations = 0
        last_attended_date = None

        for visit_idx in range(n_appointments):
            if appointment_date > end:
                break
            lead_days = int(rng.integers(PREDICTION_HORIZON_DAYS, 46))
            hour = int(rng.choice([8, 9, 10, 11, 12, 13, 14, 15],
                                  p=[.10, .18, .18, .16, .10, .12, .10, .06]))
            appointment_dt = appointment_date + pd.Timedelta(
                hours=hour, minutes=int(rng.choice([0, 15, 30, 45]))
            )
            facility = rng.choice(facilities, p=[.34, .22, .22, .22])
            service = rng.choice(services, p=[.30, .20, .20, .18, .12])
            appt_type = rng.choice(
                appointment_types,
                p=[.48, .40, .12] if visit_idx > 0 else [0.0, 0.0, 1.0],
            )

            prior_no_show_rate = prior_no_shows / prior_count if prior_count else 0.0
            prior_attendance_rate = (
                (prior_count - prior_no_shows) / prior_count if prior_count else 1.0
            )
            days_since_attended = (
                min((appointment_dt.normalize() - last_attended_date).days, 730)
                if last_attended_date is not None else 365
            )

            # Synthetic relationships only; not claims about actual patient behaviour.
            logit = -1.55 + patient_effect
            logit += .65 if area == "Rural" else (.20 if area == "Peri-urban" else 0)
            logit += .55 if transport == "Difficult" else (.20 if transport == "Sometimes difficult" else 0)
            logit += .45 if contactable == "No" else 0
            logit += .85 * prior_no_show_rate + .12 * min(prior_no_shows, 3)
            logit += .25 if hour < 9 else 0
            logit += .18 if appointment_dt.dayofweek == 0 else 0
            logit += .15 if service in ["HIV Care", "Chronic Care"] else 0
            logit += .10 if appt_type == "New Visit" else 0
            logit -= .15 if prior_count >= 3 and prior_no_shows == 0 else 0
            p_no_show = 1 / (1 + np.exp(-logit))

            draw = rng.random()
            if draw < .055:
                status = "cancelled_or_rescheduled"
            else:
                status = "no_show" if rng.random() < p_no_show else "attended"

            records.append({
                "patient_id": patient_id,
                "appointment_datetime": appointment_dt.isoformat(),
                "booking_lead_days": lead_days,
                "age": age,
                "sex": sex,
                "facility": facility,
                "service_type": service,
                "appointment_type": appt_type,
                "area": area,
                "transport_access": transport,
                "phone_contactable": contactable,
                "prior_appointment_count": prior_count,
                "prior_no_show_count": prior_no_shows,
                "prior_no_show_rate": prior_no_show_rate,
                "prior_attendance_rate": prior_attendance_rate,
                "prior_cancellation_count": prior_cancellations,
                "days_since_last_attended": days_since_attended,
                "appointment_status": status,
                "no_show": 1 if status == "no_show" else 0 if status == "attended" else np.nan,
            })

            # Update history only after the current outcome is known.
            if status == "cancelled_or_rescheduled":
                prior_cancellations += 1
            else:
                prior_count += 1
                if status == "no_show":
                    prior_no_shows += 1
                else:
                    last_attended_date = appointment_dt.normalize()

            appointment_date = appointment_dt.normalize() + pd.Timedelta(
                days=int(rng.integers(28, 121))
            )

    df = pd.DataFrame(records)
    df["appointment_datetime"] = pd.to_datetime(df["appointment_datetime"])
    return df.sort_values("appointment_datetime").reset_index(drop=True)


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_data()
    df.to_csv(DATA_PATH, index=False)
    eligible = df.dropna(subset=["no_show"])
    print(f"Saved {len(df):,} records to {DATA_PATH}")
    print(f"Eligible records: {len(eligible):,}")
    print(f"Synthetic no-show prevalence: {eligible['no_show'].mean():.1%}")


if __name__ == "__main__":
    main()
