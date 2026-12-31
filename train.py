"""
Weather Data Analysis - train.py
Reads the daily weather of Chandigarh, teaches a Random Forest to guess a
day's maximum temperature from the day before, and saves the model.

Run it with:  python train.py
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")        # save the chart to a file, do not open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

DATA_FILE = "data/chandigarh_weather.csv"
MODEL_FILE = "model/weather_model.joblib"
CHART_FILE = "screenshots/actual-vs-predicted.png"

# What the model is allowed to see: yesterday's weather, and the month of the
# year (so it can learn that June is hot and January is cold).
FEATURES = ["yesterday_max", "yesterday_min", "yesterday_mean",
            "yesterday_rain", "yesterday_humidity", "month"]


def load_data(path):
    """Read the CSV and add yesterday's weather to every row."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # shift(1) moves a column down by one row, so each row holds today's
    # answer next to yesterday's readings.
    df["yesterday_max"] = df["temp_max_c"].shift(1)
    df["yesterday_min"] = df["temp_min_c"].shift(1)
    df["yesterday_mean"] = df["temp_mean_c"].shift(1)
    df["yesterday_rain"] = df["rain_mm"].shift(1)
    df["yesterday_humidity"] = df["humidity_pct"].shift(1)
    df["month"] = df["date"].dt.month

    # The first row has no yesterday, so it goes.
    return df.dropna().reset_index(drop=True)


def show_data(df):
    """Print a short look at the data before training."""
    print("Days in the data:", len(df))
    print("Dates:", df["date"].min().date(), "to", df["date"].max().date())
    print(f"Average maximum: {df['temp_max_c'].mean():.1f} C")
    print(f"Hottest day: {df['temp_max_c'].max():.1f} C")
    print(f"Coldest maximum: {df['temp_max_c'].min():.1f} C")


def draw_chart(dates, real, guess):
    """Save one chart: the real maximum and the model's guess."""
    os.makedirs("screenshots", exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.plot(dates, real, label="Real maximum", color="#1f2937", linewidth=1.4)
    plt.plot(dates, guess, label="Model's guess", color="#c2410c", linewidth=1.2)
    plt.title("Chandigarh: real maximum temperature and the model's guess")
    plt.ylabel("Temperature (C)")
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(CHART_FILE)
    plt.close()
    print()
    print("Saved the chart to", CHART_FILE)


def main():
    df = load_data(DATA_FILE)
    show_data(df)

    X = df[FEATURES]        # yesterday's weather
    y = df["temp_max_c"]    # today's maximum temperature

    # shuffle=False keeps the days in order: train on the older years and test
    # on the newest 20%. A forecast must never be tested on days that came
    # before the days it learned from.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=200,       # 200 trees, and their guesses are averaged
        random_state=42,        # same result every time you run it
    )
    model.fit(X_train, y_train)
    guess = model.predict(X_test)

    # RMSE: square every mistake, average, take the square root. Big mistakes
    # count more. MAE: the plain average of the mistakes.
    rmse = np.sqrt(np.mean((y_test - guess) ** 2))
    mae = np.mean(np.abs(y_test - guess))

    # The lazy guess: tomorrow's maximum is the same as yesterday's. This is
    # the number the model has to beat to be worth anything.
    lazy_guess = X_test["yesterday_max"]
    lazy_mae = np.mean(np.abs(y_test - lazy_guess))

    print()
    print("Training days:", len(X_train), " test days:", len(X_test))
    print(f"RMSE (root mean squared error): {rmse:.2f} C")
    print(f"MAE (mean absolute error): {mae:.2f} C")
    print(f"Yesterday's maximum as the guess: {lazy_mae:.2f} C")

    draw_chart(df["date"].iloc[len(X_train):], y_test.values, guess)

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print("Saved the model to", MODEL_FILE)


if __name__ == "__main__":
    main()
