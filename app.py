"""
Weather Data Analysis - app.py
Type yesterday's weather for Chandigarh and the model guesses the next day's
maximum temperature.

Run it with:  streamlit run app.py
(First run python train.py, so that model/weather_model.joblib exists.)
"""

import joblib
import pandas as pd
import streamlit as st

MODEL_FILE = "model/weather_model.joblib"
DATA_FILE = "data/chandigarh_weather.csv"

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]

st.set_page_config(page_title="Weather Data Analysis", page_icon="🌡️")

st.title("Tomorrow's maximum temperature")
st.write("Type yesterday's weather for Chandigarh and the model guesses tomorrow's maximum.")

# Without the model file the app cannot answer, so say it in one plain line.
try:
    model = joblib.load(MODEL_FILE)
except FileNotFoundError:
    st.error("Model file not found. Run python train.py first, then reload this page.")
    st.stop()

# Start the form with the last day in the file, so the boxes are not empty.
last_day = pd.read_csv(DATA_FILE).tail(1).iloc[0]

left, right = st.columns(2)
with left:
    y_max = st.number_input("Yesterday's maximum (C)", -5.0, 55.0, float(last_day["temp_max_c"]), 0.5)
    y_min = st.number_input("Yesterday's minimum (C)", -5.0, 45.0, float(last_day["temp_min_c"]), 0.5)
    y_mean = st.number_input("Yesterday's average (C)", -5.0, 50.0, float(last_day["temp_mean_c"]), 0.5)
with right:
    y_rain = st.number_input("Yesterday's rain (mm)", 0.0, 300.0, float(last_day["rain_mm"]), 0.5)
    y_humidity = st.slider("Yesterday's humidity (%)", 0, 100, int(last_day["humidity_pct"]))
    month = st.selectbox("Month", MONTHS, index=11)

if st.button("Guess tomorrow's maximum", type="primary"):
    row = pd.DataFrame([{
        "yesterday_max": y_max,
        "yesterday_min": y_min,
        "yesterday_mean": y_mean,
        "yesterday_rain": y_rain,
        "yesterday_humidity": y_humidity,
        "month": MONTHS.index(month) + 1,
    }])

    guess = model.predict(row)[0]

    st.metric("Guessed maximum temperature", f"{guess:.1f} C",
              delta=f"{guess - y_max:+.1f} C from yesterday")
    st.write("Off by about 1.2 C on an average day, about the same as simply "
             "repeating yesterday's maximum.")
