# Weather Data Analysis

This project looks at eight years of real daily weather for Chandigarh and
learns to guess the next day's maximum temperature. You give it yesterday's
readings and the month, and it answers with a temperature in degrees Celsius.

![](screenshots/app.png)

It is a regression project: pandas for the table, a train and a test set, a
Random Forest, RMSE and MAE for the error, joblib to save the model, and
Streamlit for the app.

## The question

If today's maximum was 18.4 C, what will tomorrow's be?

A weather service answers that with satellites, wind, pressure and a physics
model. This project answers it with one much smaller idea: tomorrow is usually
close to today, and the month tells you which part of the year you are in. That
is all the model is allowed to see.

## The numbers this project got

| What | Result |
| --- | --- |
| Days in the data | 2,918 (2 Jan 2018 to 28 Dec 2025) |
| Training days / test days | 2,334 / 584 |
| RMSE (root mean squared error) | **1.66 C** |
| MAE (mean absolute error) | **1.22 C** |
| Simply repeating yesterday's maximum | MAE **1.19 C** |
| Average maximum temperature | 28.9 C |
| Hottest day / coldest maximum | 43.9 C / 11.4 C |

## The honest part

The model's average mistake is 1.22 C. If you did no machine learning at all
and just said "tomorrow will be the same as yesterday", your average mistake
would be 1.19 C.

So on this data the model is not better than the lazy guess. It is about the
same, a hair worse on average and a hair better on the big misses (RMSE 1.66 C
against 1.70 C for the lazy guess). `train.py` prints both numbers every time
it runs, and the app says it in one line.

This is worth knowing rather than hiding. For one day ahead, a maximum
temperature really is mostly yesterday's maximum, and a forest of decision
trees cannot invent information that is not in the five numbers it is given.
A real forecast earns its accuracy from wind, pressure and satellite data,
which this project does not have.

## The data

The data is the **Open-Meteo historical weather archive** (ERA5 reanalysis) for
Chandigarh, latitude 30.7333, longitude 76.7794, daily values from 1 January
2018 to 28 December 2025:
https://open-meteo.com/en/docs/historical-weather-api

One row per day: `date`, `temp_max_c`, `temp_min_c`, `temp_mean_c`, `rain_mm`,
`humidity_pct`. The CSV is bundled, so the project needs no internet and no API
key.

## How to run it

This needs Python 3.12 or newer. Check yours with `python --version`.

Inside this folder:

1. `pip install -r requirements.txt`
2. `python train.py`
3. `streamlit run app.py`

Step 2 saves the model to `model/weather_model.joblib` and draws the chart. The
app opens at http://localhost:8501. Run step 2 first: without the model file the
app shows one line asking you to run `train.py`, and nothing else.

Optional, in a second terminal window: `python predict.py` prints the last three
days with the guess next to the real maximum, then the guess for the next day.

## What each file is

```
weather-data-analysis/
├── data/chandigarh_weather.csv     2,918 days of real weather, one row each
├── train.py                        reads the data, trains, saves the model
├── predict.py                      the last few days in the terminal
├── app.py                          the Streamlit app
├── requirements.txt                the packages to install
├── screenshots/                    the pictures used on the project page
├── model/                          created by train.py, not in git
└── README.md
```

## What RMSE and MAE mean

Both measure how far the guess is from the truth, in degrees Celsius, so
smaller is better.

**MAE** is the plain average of the mistakes, ignoring the sign. An MAE of
1.22 C means the guess is off by 1.22 degrees on an average day.

**RMSE** squares every mistake before averaging, then takes the square root.
Squaring makes a 6 degree miss count much more than six 1 degree misses, so RMSE
is always a little higher than MAE. When RMSE is close to MAE, the mistakes are
even in size; when RMSE is much higher, there are a few bad days.

## How the model learns

1. Read the CSV with pandas and sort by date.
2. `shift(1)` puts yesterday's readings on the same row as today's maximum, so
   each row has the answer and the inputs side by side. The first day has no
   yesterday and is dropped.
3. Add the month, so the model can learn that June is hot and January is cold.
4. Split in time order with `train_test_split(..., shuffle=False)`: the older
   years train, the newest 20% is the test. A forecast must never be tested on
   days that came before the days it learned from.
5. Train a `RandomForestRegressor` with 200 trees and average their guesses.
6. Measure RMSE and MAE on the test days, and compare with the lazy guess.
7. Save the forest with `joblib.dump` and draw the chart.

## What it does not do

- It does not predict rain, wind or a week ahead.
- It only works for Chandigarh, because it learned Chandigarh's weather.
- It is a teaching project, not something to plan a trip around.
