"""
Weather Data Analysis - predict.py
Loads the model saved by train.py and prints the last few days, with the
model's guess for the next day next to the real maximum.

Run it with:  python predict.py
(First run python train.py, so that model/weather_model.joblib exists.)
"""

import joblib
import pandas as pd

MODEL_FILE = "model/weather_model.joblib"
DATA_FILE = "data/chandigarh_weather.csv"

FEATURES = ["yesterday_max", "yesterday_min", "yesterday_mean",
            "yesterday_rain", "yesterday_humidity", "month"]


def load_data(path):
    """Read the CSV and add yesterday's weather, the same way train.py does."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["yesterday_max"] = df["temp_max_c"].shift(1)
    df["yesterday_min"] = df["temp_min_c"].shift(1)
    df["yesterday_mean"] = df["temp_mean_c"].shift(1)
    df["yesterday_rain"] = df["rain_mm"].shift(1)
    df["yesterday_humidity"] = df["humidity_pct"].shift(1)
    df["month"] = df["date"].dt.month

    return df.dropna().reset_index(drop=True)


def main():
    model = joblib.load(MODEL_FILE)
    df = load_data(DATA_FILE)

    # Every row already holds yesterday's weather and the real maximum of that
    # same day, so the last three days can show the guess next to the truth.
    last_days = df.tail(3).reset_index(drop=True)
    guesses = model.predict(last_days[FEATURES])

    print("Chandigarh, the last three days in the file")
    print()
    for i in range(3):
        day = last_days.iloc[i]
        real = day["temp_max_c"]
        off_by = abs(guesses[i] - real)
        print(day["date"].date(),
              f"| yesterday {day['yesterday_max']:.1f} C",
              f"| guessed {guesses[i]:.1f} C",
              f"| real {real:.1f} C",
              f"| off by {off_by:.1f} C")

    # Tomorrow has no row in the file yet. Yesterday's weather for tomorrow is
    # the newest day, so that one row is built by hand.
    newest = df.iloc[-1]
    tomorrow = pd.DataFrame([{
        "yesterday_max": newest["temp_max_c"],
        "yesterday_min": newest["temp_min_c"],
        "yesterday_mean": newest["temp_mean_c"],
        "yesterday_rain": newest["rain_mm"],
        "yesterday_humidity": newest["humidity_pct"],
        "month": newest["date"].month,
    }])
    guess = model.predict(tomorrow)[0]

    print()
    print("Newest day in the file:", newest["date"].date(),
          f"with a maximum of {newest['temp_max_c']:.1f} C")
    print(f"Guess for the next day: {guess:.1f} C")


if __name__ == "__main__":
    main()
