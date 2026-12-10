# Final Project Report: Weather Data Analysis and Prediction

**Course:** BSE Fall 2023 – Data Science (Semester Group Project)
**Team:** Iraj Fatima (`BSEF23M502`), Daniyal Karamat (`BSEF23M519`), Muhammad Talha (`BSEF23M523`), Sajjal Fatima (`BSEF23M527`)
**Data Source:** Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com/v1/archive`, ERA5/IFS Reanalysis, CC BY 4.0)

---

## 1. Executive Summary

This project builds a complete, leakage-free data science pipeline over **10 complete calendar years (1 January 2016 – 31 December 2025)** of daily historical weather records across **20 globally diverse cities** spanning 6 continents and multiple climate zones (**73,060 city-day observations**). Following rigorous data auditing, exploratory analysis, skewness/outlier investigation, and chronological `80:20` per-city splitting (`2016–2023` train / `2024–2025` test), we developed and compared supervised models for two tasks:

- **Next-Day Maximum Temperature Regression:** Tuned `HistGradientBoostingRegressor` achieved **Test RMSE = 2.2112 °C**, **MAE = 1.5974 °C**, and **R² = 0.9484**.
- **Rainy vs. Non-Rainy Day Classification** (excluding all precipitation and weather-code columns): Tuned `HistGradientBoostingClassifier` achieved **Test Accuracy = 86.27%**, **Precision = 87.57%**, **Recall = 84.51%**, **F1 = 0.8601**, and **ROC-AUC = 0.9433**.
- **Advanced Techniques:** Adding **Cyclical Encoding** (`sin`/`cos` for wind direction, day of year, and month) and **Causal 3-Day/7-Day Rolling-Window Features** improved both linear and gradient-boosted models on the held-out `2024–2025` test set.

---

## 2. Data Collection & Dataset Construction

- **Collection Script:** `01_data_collection.py` queried the Open-Meteo archive endpoint with `timezone=auto` for 17 daily weather variables across 20 cities:
  - *North America:* New York, Los Angeles, Toronto, Mexico City
  - *South America:* São Paulo, Buenos Aires
  - *Europe:* London, Madrid, Reykjavik, Moscow
  - *Africa:* Cairo, Lagos, Cape Town, Nairobi
  - *Asia:* Dubai, Karachi, Mumbai, Tokyo, Singapore
  - *Oceania:* Sydney
- **Integrity Audit:** All 20 cities returned **3,653 consecutive days** (including leap years 2016, 2020, 2024) for **73,060 total rows**, **0 missing dates**, **0 original missing cells**, **0 duplicate `(city, date)` pairs**, and **0 physical plausibility violations** (temperature ordering, humidity/cloud bounds, non-negative precipitation/wind, sunshine ≤ daylight).
- **Derived Attributes:** Added `year`, `month`, `day`, `day_of_year`, `hemisphere`, and hemisphere-aware meteorological `season` (inverting seasons for Southern Hemisphere cities).

---

## 3. Data Cleaning, Artificial Missingness, Skewness & Outliers

- **Zero-Leakage Target & Lag Construction:** Both targets (`target_next_day_tmax = groupby('city')['temperature_2m_max'].shift(-1)` and `target_is_rainy = (precipitation_sum > 0).astype(int)`) and per-city 1-day lagged features (`lag1_*`) were constructed from the **original clean values first**.
- **5% Artificial Missingness Experiment:** On a separate working copy (`data/weather_artificial_missing.csv`), ~5% missing values (~3,600–3,687 cells per column) were injected into 8 input features while leaving targets and target-constructing columns untouched. Distribution-aware mean/median imputation reduced missingness to 0 (`data/weather_cleaned.csv`), and all ML pipelines refit their imputers **strictly on the training split (`2016–2023`)**.
- **Skewness Analysis:** `precipitation_sum` (skew `7.629`), `rain_sum` (`7.781`), `wind_gusts_10m_max` (`1.854`), `precipitation_hours` (`1.542`), and `wind_speed_10m_max` (`1.106`) were strongly right-skewed; `log1p` substantially reduced skewness across all five (e.g., `wind_speed_10m_max`: `1.106 → -0.038`). `surface_pressure_mean` (`-2.196`, driven by high-altitude Mexico City and Nairobi) improved to `-0.910` under Yeo-Johnson. Approximately symmetric variables were intentionally left untransformed.
- **Outlier Detection (IQR & Modified Z-Score/MAD):** Contextual inspection confirmed that flagged extremes were genuine meteorological events or geographic elevation effects—such as **Karachi's 304.9 mm monsoon cloudburst (2019-08-11)**, **Mumbai's 251.1 mm & 199.9 mm downpours**, **Dubai's 47.3 °C summer peak (2018-08-09)**, **Moscow's −31.1 °C winter freeze (2017-01-08)**, and **Mexico City's ~780 hPa high-altitude pressure**. Accordingly, all genuine weather records were retained rather than blindly deleted.

---

## 4. Feature Selection, Split Strategy & Modeling Results

- **Chronological Split:** Every city was split chronologically at `2024-01-01`: `2016–2023` (80.0% Train: 58,420 regression / 58,440 classification rows) and `2024–2025` (20.0% Test: 14,600 regression / 14,620 classification rows), with zero temporal overlap.
- **Feature Selection:** Forward Feature Selection and Backward Feature Elimination (`SequentialFeatureSelector` with 3-fold `TimeSeriesSplit` on training data only) selected compact, physically meaningful predictors while excluding `precipitation_sum`, `rain_sum`, `precipitation_hours`, and `weather_code` from classification.

### 4.1 Regression Comparison (Next-Day Maximum Temperature)

| Model | 5-Fold Time-Aware CV RMSE (°C) | Train RMSE | Train R² | Test MAE (°C) | Test MSE | Test RMSE (°C) | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | `2.388 ± 0.049` | 2.383 | 0.9372 | 1.778 | 5.955 | 2.440 | 0.9372 |
| Random Forest Regressor | `2.314 ± 0.069` | 1.648 | 0.9700 | 1.672 | 5.381 | 2.320 | 0.9433 |
| HistGradientBoosting (Baseline) | `2.210 ± 0.058` | 2.051 | 0.9535 | 1.622 | 5.042 | 2.245 | 0.9468 |
| **HistGradientBoosting (Tuned)** | — | — | — | **1.5974** | **4.8896** | **2.2112** | **0.9484** |

### 4.2 Classification Comparison (Rainy vs. Non-Rainy Day)

Class balance was nearly even globally (`50.21%` Rainy / `49.79%` Non-Rainy), though strongly imbalanced at the city level (e.g., Cairo/Dubai `<10%` rainy vs. Singapore/Reykjavik `>80%` rainy), making F1-score and ROC-AUC essential alongside Accuracy.

| Model | 5-Fold Time-Aware CV AUC | Train Acc | Test Acc | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.9213 ± 0.0029` | 0.8376 | 0.8358 | 0.8454 | 0.8217 | 0.8333 | 0.9171 |
| Random Forest Classifier | `0.9379 ± 0.0036` | 0.9021 | 0.8540 | 0.8594 | 0.8462 | 0.8527 | 0.9367 |
| HistGradientBoosting (Baseline) | `0.9421 ± 0.0032` | 0.8814 | 0.8585 | 0.8712 | 0.8414 | 0.8560 | 0.9416 |
| **HistGradientBoosting (Tuned)** | — | — | **0.8627** | **0.8757** | **0.8451** | **0.8601** | **0.9433** |

---

## 5. Advanced Techniques (Before-and-After Impact)

1. **Cyclical Encoding (`sin`/`cos` for wind direction, day of year, and month):** Eliminated wrap-around discontinuities (`359° ↔ 1°` and `Dec 31 ↔ Jan 1`), reducing Ridge Test RMSE from `2.4403` to `2.4238 °C` (`-0.0164 °C`), boosting Logistic ROC-AUC (`0.9171 → 0.9180`), and boosting HGB Classification ROC-AUC (`0.9417 → 0.9431`).
2. **Causal Multi-Day Rolling-Window Features (3-Day & 7-Day Per-City Stats + Cyclical):** Captured multi-day synoptic persistence without lookahead, improving HGB Regression RMSE (`2.2430 → 2.2398 °C`) and MAE (`1.6204 → 1.6179 °C`), and improving HGB Classification F1 (`0.8585 → 0.8608`) and ROC-AUC (`0.9417 → 0.9444`).

---

## 6. Interpretations, Regional/Seasonal Patterns & Limitations

- **Feature Drivers:** Permutation importance confirmed that next-day max temperature is driven primarily by current-day `temperature_2m_max`, thermal momentum (`temp_max_diff_1d`), `dew_point_2m_mean`, `day_of_year`, and `city`, whereas rainy-day classification is driven by `cloud_cover_mean`, `relative_humidity_2m_mean`, `sunshine_duration`, `wind_gusts_10m_max`, and `surface_pressure_mean`.
- **Geographic & Seasonal Variation:** Tropical cities (Singapore, Lagos, Nairobi) exhibit low temperature RMSE (`<1.1 °C`), while mid-latitude continental cities (Toronto, Moscow, New York) experience larger errors during **Spring** (`2.606 °C` RMSE) due to rapid frontal passages. Classification F1 peaks in **Summer** (`0.8916`) and dips in **Winter** (`0.8229`).
- **Reanalysis Limitation:** Open-Meteo historical records derive from gridded reanalysis models (ERA5/IFS), which blend observations with numerical weather models across spatial grid cells. Localized convective storms, urban heat islands, and microclimatic rain-gauge spikes are smoother in reanalysis data than in direct point-station measurements.

---

## 7. References

- Open-Meteo Historical Weather API Documentation: https://open-meteo.com/en/docs/historical-weather-api
- Open-Meteo General API Documentation: https://open-meteo.com/en/docs
- Open-Meteo OpenAPI Specification: https://github.com/open-meteo/open-meteo/blob/main/openapi/historical-weather.yml
- Open-Meteo Data Licence & Terms (CC BY 4.0): https://open-meteo.com/en/features
