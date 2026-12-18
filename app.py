import datetime as dt
import joblib
import holidays
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hotel Cancellation Risk", page_icon="🏨")

@st.cache_resource
def load_model():
    return joblib.load("hotel_cancellation_model.pkl")

model = load_model()

st.title("🏨 Hotel Booking Cancellation Risk")
st.write("Enter a booking to see how likely it is to be cancelled. "
         "Only information known **at booking time** is used.")

# ---------- Inputs ----------
c1, c2 = st.columns(2)
with c1:
    hotel = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
    arrival = st.date_input("Arrival date", dt.date(2017, 7, 15),
                            min_value=dt.date(2015, 7, 1), max_value=dt.date(2017, 12, 31))
    lead_time = st.number_input("Lead time (days between booking and arrival)", 0, 730, 60)
    weekend_nights = st.number_input("Weekend nights", 0, 20, 1)
    week_nights = st.number_input("Week nights", 0, 30, 2)
    adults = st.number_input("Adults", 1, 10, 2)
    children = st.number_input("Children", 0, 10, 0)
    babies = st.number_input("Babies", 0, 5, 0)
    adr = st.number_input("Price per night (ADR)", 0.0, 1000.0, 100.0)
    requests = st.number_input("Special requests", 0, 5, 0)
with c2:
    market = st.selectbox("Market segment", ["Online TA", "Offline TA/TO", "Direct", "Groups",
                                             "Corporate", "Complementary", "Aviation"])
    channel = st.selectbox("Distribution channel", ["TA/TO", "Direct", "Corporate", "GDS"])
    deposit = st.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
    customer = st.selectbox("Customer type", ["Transient", "Transient-Party", "Contract", "Group"])
    meal = st.selectbox("Meal", ["BB", "HB", "FB", "SC"])
    room = st.selectbox("Reserved room type", list("ABCDEFGHL"))
    agent = st.number_input("Agent ID (0 = no agent)", 0, 600, 9)
    repeated = st.checkbox("Repeated guest")
    prev_cancel = st.number_input("Previous cancellations", 0, 30, 0)
    prev_kept = st.number_input("Previous bookings not cancelled", 0, 80, 0)

# ---------- Build the same features as the notebook ----------
pt = holidays.Portugal(years=[arrival.year])
near = any(abs((arrival - h).days) <= 2 for h in pt.keys())
nights = weekend_nights + week_nights
history = prev_cancel + prev_kept
weekday = arrival.weekday()

row = {
    "hotel": hotel,
    "lead_time": lead_time,
    "arrival_date_month": arrival.strftime("%B"),
    "arrival_date_week_number": arrival.isocalendar()[1],
    "arrival_date_day_of_month": arrival.day,
    "stays_in_weekend_nights": weekend_nights,
    "stays_in_week_nights": week_nights,
    "adults": adults, "children": children, "babies": babies,
    "meal": meal, "market_segment": market, "distribution_channel": channel,
    "is_repeated_guest": int(repeated),
    "previous_cancellations": prev_cancel,
    "previous_bookings_not_canceled": prev_kept,
    "reserved_room_type": room, "deposit_type": deposit, "agent": agent,
    "customer_type": customer, "adr": adr, "total_of_special_requests": requests,
    "total_nights": nights, "booking_value": adr * nights,
    "near_holiday": int(near),
    "total_guests": adults + children + babies,
    "has_children": int(children + babies > 0),
    "arrival_weekday": weekday,
    "weekend_arrival": int(weekday in (4, 5)),
    "booking_month": (arrival - dt.timedelta(days=int(lead_time))).month,
    "has_history": int(history > 0),
    "previous_cancel_rate": prev_cancel / history if history else 0.0,
    "has_agent": int(agent > 0),
    "has_company": 0,
}
X = pd.DataFrame([row])[list(model.feature_names_in_)]

# ---------- Prediction ----------
if st.button("Predict risk", type="primary"):
    p = float(model.predict_proba(X)[0, 1])
    level = "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"
    st.metric("Cancellation probability", f"{p:.0%}")
    if level == "High":
        st.error("High risk: reconfirm this booking before arrival.")
    elif level == "Medium":
        st.warning("Medium risk: consider a reminder message.")
    else:
        st.success("Low risk: no action needed.")
    st.caption(f"Booking value: {adr * nights:,.0f}. Risk levels: High ≥ 60%, Medium 30-60%, Low < 30%.")

st.divider()
st.caption("Model: XGBoost trained on hotel bookings from July 2015 to April 2017 (two hotels in Portugal). "
           "Special requests and price can change after booking, so treat results as a guide. "
           "Data and details: github.com/YOUR-USERNAME/hotel-cancellation-analysis")
