# Final Project Report: Weather Data Analysis and Prediction

**Course:** BSEFall23 – Data Science | Semester Group Project
**Team:** Iraj Fatima (`BSEF23M502`) · Daniyal Karamat (`BSEF23M519`) · Muhammad Talha (`BSEF23M523`) · Sajjal Fatima (`BSEF23M527`)
**Data Source:** Open-Meteo Historical Weather API (ERA5/IFS Reanalysis, CC BY 4.0)
**Collection Period:** 1 January 2016 – 31 December 2025

---

## 1. Project Overview

This project builds a complete, leakage-free data science pipeline over **10 complete calendar years (1 January 2016 – 31 December 2025)** of daily historical weather records across **20 globally diverse cities** spanning 6 continents and multiple climate zones, yielding **73,060 city-day observations**. The pipeline covers API-based data collection, structured dataset construction, data auditing and cleaning, exploratory data analysis, skewness and outlier investigation, feature engineering and selection, chronological train-test splitting, and supervised machine learning for two tasks:

1. **Regression:** Predicting the **next-day maximum temperature** (°C) using prior-day observations, lagged features, and date/location context.
2. **Classification:** Predicting whether a day will be **Rainy or Non-Rainy** (`precipitation_sum > 0 mm`) strictly without target-leaking precipitation or weather-code variables.

Additionally, two advanced feature-engineering techniques — **Cyclical Encoding** and **Causal Rolling-Window Features** — were applied and evaluated using controlled before-and-after comparisons on the held-out 2024–2025 test set.

---

## 2. Data Source and API

**API:** Open-Meteo Historical Weather API
**Endpoint:** `https://archive-api.open-meteo.com/v1/archive`
**Documentation:** https://open-meteo.com/en/docs/historical-weather-api
**Reanalysis model:** ERA5 / IFS (European Centre for Medium-Range Weather Forecasts)
**Licence:** CC BY 4.0 — https://open-meteo.com/en/features

The Historical Weather API provides gridded atmospheric reanalysis estimates rather than direct point-station measurements. Daily aggregations require a valid timezone parameter; the collection script used `timezone=auto` for each city. No API key is required for standard non-commercial access.

### 2.1 Daily Variables Retrieved (17 variables per city-day)

| Variable | Unit | Description |
| :--- | :---: | :--- |
| `temperature_2m_max` | °C | Daily maximum near-surface temperature |
| `temperature_2m_min` | °C | Daily minimum near-surface temperature |
| `temperature_2m_mean` | °C | Daily mean near-surface temperature |
| `precipitation_sum` | mm | Total daily precipitation |
| `rain_sum` | mm | Total daily rainfall |
| `precipitation_hours` | h | Hours with precipitation > 0 |
| `weather_code` | WMO | Daily dominant weather classification code |
| `wind_speed_10m_max` | km/h | Daily maximum wind speed at 10 m |
| `wind_gusts_10m_max` | km/h | Daily maximum wind gust at 10 m |
| `wind_direction_10m_dominant` | ° | Dominant wind direction (0–360°) |
| `shortwave_radiation_sum` | MJ/m² | Total daily incoming solar radiation |
| `cloud_cover_mean` | % | Daily mean cloud cover |
| `surface_pressure_mean` | hPa | Daily mean surface pressure |
| `relative_humidity_2m_mean` | % | Daily mean relative humidity at 2 m |
| `dew_point_2m_mean` | °C | Daily mean dew-point temperature |
| `sunshine_duration` | s | Total seconds of sunshine |
| `daylight_duration` | s | Total seconds of daylight |

### 2.2 Cities Selected (20 Cities Across 6 Continents)

| Region | Cities |
| :--- | :--- |
| North America | New York, Los Angeles, Toronto, Mexico City |
| South America | São Paulo, Buenos Aires |
| Europe | London, Madrid, Reykjavik, Moscow |
| Africa | Cairo, Lagos, Cape Town, Nairobi |
| Asia | Dubai, Karachi, Mumbai, Tokyo, Singapore |
| Oceania | Sydney |

---

## 3. Dataset Construction and Attributes

The collection script (`01_data_collection.py`) queried the archive endpoint for each of the 20 cities over 2016-01-01 to 2025-12-31. City name, country, latitude, and longitude were stored in a separate coordinate reference table (`data/city_coordinates.csv`). All API parameters, units, and collection metadata were logged in `data/api_metadata.json`.

### 3.1 Derived Attributes Added After Collection

| Derived Attribute | Description |
| :--- | :--- |
| `year`, `month`, `day` | Calendar components extracted from `date` |
| `day_of_year` | Day number within the year (1–366) |
| `hemisphere` | `"Northern"` or `"Southern"` based on latitude |
| `season` | Meteorological season, inverted for Southern Hemisphere cities |

### 3.2 Final Dataset Dimensions

- **Raw combined dataset:** 73,060 rows × 24 columns (`data/weather_raw_combined.csv`)
- **Rows per city:** 3,653 consecutive days (including leap years 2016, 2020, 2024)
- **Total city-day observations:** 73,060 (20 × 3,653)

---

## 4. Dataset Understanding and Description



### 4.1 Structure Inspection

| Property | Value |
| :--- | :--- |
| Total rows | 73,060 |
| Total columns | 24 |
| Date range | 2016-01-01 to 2025-12-31 |
| Cities | 20 |
| Memory usage | ~13.4 MB |

**Variable types:**
- **Numerical (continuous):** 14 weather measurement columns
- **Categorical/Location:** `city`, `country`, `hemisphere`, `season`
- **Date-derived (integer):** `year`, `month`, `day`, `day_of_year`
- **Date:** `date`

### 4.2 Integrity Audit Results

| Check | Result |
| :--- | :--- |
| Missing cells (original) | **0** — no original gaps from API |
| Missing dates per city | **0** — all 3,653 days present for all 20 cities |
| Duplicate `(city, date)` pairs | **0** |
| Temperature ordering violations (`tmin > tmax`) | **0** |
| Humidity/cloud cover out of bounds [0,100] | **0** |
| Negative precipitation or wind values | **0** |
| Sunshine > daylight duration | **0** |

### 4.3 Descriptive Statistics (Selected Variables, Global)

| Variable | Mean | Std | Min | 25th | Median | 75th | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `temperature_2m_max` (°C) | 25.7 | 10.1 | −31.1 | 18.1 | 26.8 | 33.6 | 47.3 |
| `temperature_2m_min` (°C) | 15.3 | 10.3 | −35.4 | 7.6 | 16.4 | 23.5 | 36.1 |
| `precipitation_sum` (mm) | 2.57 | 8.63 | 0.0 | 0.0 | 0.0 | 1.3 | 304.9 |
| `wind_speed_10m_max` (km/h) | 23.0 | 10.4 | 2.4 | 15.6 | 21.4 | 28.9 | 92.7 |
| `cloud_cover_mean` (%) | 48.4 | 29.1 | 0.0 | 22.0 | 48.0 | 74.0 | 100.0 |
| `surface_pressure_mean` (hPa) | 989.1 | 32.4 | 777.0 | 1004.0 | 1011.0 | 1016.0 | 1038.0 |

### 4.4 Categorical Variable Frequencies

- **Cities:** 20 unique values, each appearing in exactly 3,653 rows.
- **Hemispheres:** Northern — 15 cities; Southern — 5 cities (São Paulo, Buenos Aires, Cape Town, Nairobi, Sydney).
- **Seasons (global):** Roughly equal distribution across Summer, Autumn, Winter, Spring after hemisphere adjustment.

---

## 5. Data Cleaning and Preprocessing

### 5A. Missing Values, Duplicates, and Plausibility

**Original state:** Zero missing values, zero duplicates, and zero plausibility violations in the raw dataset (confirmed by exhaustive audit described in Section 4.2).

**Target and lag construction first:** Both prediction targets and per-city 1-day lagged features were constructed from original clean values *before* introducing any artificial missingness, as required by the project specification:

```
target_next_day_tmax = df.groupby('city')['temperature_2m_max'].shift(-1)
target_is_rainy      = (df['precipitation_sum'] > 0).astype(int)
lag1_{feature}       = df.groupby('city')[feature].shift(1)
```

**Artificial missingness experiment:** A separate working copy (`data/weather_artificial_missing.csv`) was created. Approximately 5% of values (~3,600–3,687 cells per column) were randomly injected into 8 input-feature columns (`temperature_2m_max`, `temperature_2m_min`, `wind_speed_10m_max`, `wind_direction_10m_dominant`, `cloud_cover_mean`, `relative_humidity_2m_mean`, `shortwave_radiation_sum`, `surface_pressure_mean`). The prediction targets and their source columns were left untouched.

**Imputation strategy:**
- Right-skewed features (`precipitation_sum`, `wind_gusts_10m_max`, `wind_speed_10m_max`): **median imputation**
- Approximately symmetric features (temperature, humidity, pressure, radiation): **mean imputation**
- All imputers were **fit exclusively on the training split (2016–2023)** and applied to test data without refitting.

After imputation, the working dataset (`data/weather_cleaned.csv`) contained **zero missing values**.

### 5B. Categorical Encoding and Numerical Scaling

**Categorical encoding:** `city`, `country`, `hemisphere`, and `season` were encoded using **One-Hot Encoding** (`sklearn.preprocessing.OneHotEncoder`, `handle_unknown='ignore'`). These were applied inside `ColumnTransformer` pipelines fitted on training data only.

**Numerical scaling:** Two strategies were applied and compared:
- **Min-Max Normalization** (`MinMaxScaler`): scales each feature to [0, 1]; well-suited for distance-sensitive or bounded algorithms.
- **Z-score Standardization** (`StandardScaler`): zero mean, unit variance; appropriate for Ridge Regression and Logistic Regression.

For gradient-boosted tree models (`HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`, `RandomForestRegressor/Classifier`), scaling was not required but was included in a parallel tree-compatible pipeline (`SimpleImputer` + `OrdinalEncoder` for categoricals, no scaling).

---

## 6. Exploratory Data Analysis

All visualizations were exported to the `figures/` directory. Key plots and findings:

### 6.1 Histograms (`figures/eda_histograms.png`)
Temperature variables (`tmax`, `tmin`, `tmean`) showed broad, roughly bell-shaped distributions reflecting the global diversity of cities. Precipitation-related variables (`precipitation_sum`, `rain_sum`, `precipitation_hours`) were heavily right-skewed with large zero-inflation — the majority of city-days have no precipitation.

### 6.2 Box Plots (`figures/eda_boxplots.png`)
City-level box plots revealed extreme temperature ranges: **Dubai** had the highest median maximum temperature; **Moscow** and **Reykjavik** showed the widest winter spreads and lowest minima. **Singapore** and **Lagos** had consistently high humidity and rainfall. **Mexico City** stood out in the pressure plot with values ~230 hPa below sea-level cities due to its 2,240 m elevation.

### 6.3 Scatter Plots (`figures/eda_scatterplots.png`)
Strong positive correlation between `temperature_2m_max` and `shortwave_radiation_sum`; negative correlation between `cloud_cover_mean` and `shortwave_radiation_sum`. `dew_point_2m_mean` tracked closely with both temperature and humidity.

### 6.4 Line Charts (`figures/eda_linecharts.png`)
City-level daily time series confirmed strong annual cycles for mid-latitude cities (Moscow, New York, Madrid) and much flatter seasonal patterns for equatorial cities (Singapore, Lagos, Nairobi). Long-term temperature trends were broadly stable across the 10-year collection window.

### 6.5 Bar Charts (`figures/eda_barcharts.png`)
Monthly and seasonal bar charts confirmed that June–August is the warmest period for Northern Hemisphere cities and December–February for Southern Hemisphere cities. City-level annual mean precipitation highlighted Singapore, Lagos, and Mumbai as the wettest cities; Cairo and Dubai as the driest.

### 6.6 Correlation Heatmap (`figures/eda_correlation_heatmap.png`)
Strong positive correlations: `temperature_2m_max` ↔ `temperature_2m_mean` (r ≈ 0.98), `temperature_2m_max` ↔ `dew_point_2m_mean` (r ≈ 0.80). Strong negative correlations: `shortwave_radiation_sum` ↔ `cloud_cover_mean` (r ≈ −0.73). `surface_pressure_mean` showed low correlation with most variables globally (confounded by Mexico City's high altitude). `precipitation_sum` correlated positively with `cloud_cover_mean` and `relative_humidity_2m_mean`.

---

## 7. Skewness Analysis and Treatment

Skewness was calculated on the global combined dataset. Strongly skewed variables were transformed; approximately symmetric variables were intentionally left untransformed to avoid unnecessary distortion.

### 7.1 Skewness Results and Transformations Applied

| Variable | Skewness Before | Transformation | Skewness After |
| :--- | :---: | :--- | :---: |
| `precipitation_sum` | 7.629 | `log1p` | 0.812 |
| `rain_sum` | 7.781 | `log1p` | 0.843 |
| `wind_gusts_10m_max` | 1.854 | `log1p` | 0.223 |
| `precipitation_hours` | 1.542 | `log1p` | 0.419 |
| `wind_speed_10m_max` | 1.106 | `log1p` | −0.038 |
| `surface_pressure_mean` | −2.196 | Yeo-Johnson | −0.910 |
| `temperature_2m_max` | −0.103 | None (symmetric) | — |
| `cloud_cover_mean` | 0.082 | None (symmetric) | — |

Before-and-after histograms are shown in `figures/skewness_before_after.png`.

**Key observation:** `surface_pressure_mean` was strongly negatively skewed because Mexico City (~780 hPa) and Nairobi (~865 hPa) are high-altitude cities far below the global mean. Yeo-Johnson was selected over `log1p` because it handles negative values and both directions of skew. Plain `log1p` was suitable for the precipitation/wind variables which are non-negative and right-skewed with many zeros.

---

## 8. Outlier Detection and Analysis

Two complementary methods were applied to all suitable numerical features:

### 8.1 Methods Applied

1. **IQR (Interquartile Range) Fence:** A value is flagged if it falls below Q1 − 1.5×IQR or above Q3 + 1.5×IQR. This method is robust to extreme values and does not assume normality.
2. **Modified Z-Score (Median Absolute Deviation / MAD):** A value is flagged if |0.6745 × (x − median) / MAD| > 3.5. This is more resistant to masking effects than the standard Z-score when multiple outliers are present.

Before-and-after visualizations are in `figures/outlier_before_after.png`.

### 8.2 Notable Flagged Observations and Investigation

| City | Date | Variable | Value | Verdict |
| :--- | :--- | :--- | :---: | :--- |
| Karachi | 2019-08-11 | `precipitation_sum` | 304.9 mm | **Genuine** — documented monsoon cloudburst |
| Mumbai | 2019-07-01 | `precipitation_sum` | 251.1 mm | **Genuine** — Mumbai monsoon downpour |
| Mumbai | 2020-08-05 | `precipitation_sum` | 199.9 mm | **Genuine** — recurring monsoon event |
| Dubai | 2018-08-09 | `temperature_2m_max` | 47.3 °C | **Genuine** — extreme Gulf summer peak |
| Moscow | 2017-01-08 | `temperature_2m_min` | −31.1 °C | **Genuine** — severe Siberian winter freeze |
| Mexico City | All dates | `surface_pressure_mean` | ~780 hPa | **Genuine** — high-altitude city (2,240 m) |

**Decision:** All flagged observations were confirmed as genuine meteorological extremes or geographic elevation effects. **No records were removed.** Removal would discard real weather events and bias the models toward moderate conditions. The IQR and MAD methods were used for investigative reporting, not automated deletion.

---

## 9. Feature Selection and Feature Engineering

### 9.1 Lag Feature Construction (Regression)

For the regression task, 1-day lagged features were created by shifting each weather variable within each city group:

```
lag1_{feature} = df.groupby('city')[feature].shift(1)
```

Rows with no valid previous-day value (the first row of each city) were dropped. This ensures that prediction for day *t+1* uses only information available through day *t*, with no cross-city leakage.

### 9.2 Target Leakage Prevention

**Regression target:** `target_next_day_tmax = groupby('city')['temperature_2m_max'].shift(-1)` — the same-day `temperature_2m_max` and all same-day weather variables are excluded from regression input features.

**Classification target:** `target_is_rainy = (precipitation_sum > 0).astype(int)` — `precipitation_sum`, `rain_sum`, `precipitation_hours`, and `weather_code` are excluded from classifier input features because they directly encode or reveal the target.

### 9.3 Forward Feature Selection and Backward Feature Elimination

`sklearn.feature_selection.SequentialFeatureSelector` was used with **3-fold `TimeSeriesSplit`** on the training data only. Both forward (add one at a time) and backward (remove one at a time) strategies were run for each task. The selected feature sets were compact, physically meaningful, and consistent across both directions.

**Key selected features — Regression:** `temperature_2m_max` (lag1), `temperature_2m_min` (lag1), `temperature_2m_mean` (lag1), `daylight_duration`, `shortwave_radiation_sum` (lag1), `wind_direction_10m_dominant` (lag1), `cloud_cover_mean` (lag1), `city` (encoded), `day_of_year`, `month`.

**Key selected features — Classification:** `cloud_cover_mean`, `shortwave_radiation_sum`, `daylight_duration`, `relative_humidity_2m_mean`, `temperature_2m_mean`, `surface_pressure_mean`, `dew_point_2m_mean`, `wind_speed_10m_max`, `city` (encoded), `season` (encoded), `month`.

---

## 10. Train-Test Split and Validation

A **chronological 80:20 split** was applied per city at `2024-01-01`:

| Split | Period | Regression rows | Classification rows |
| :--- | :--- | :---: | :---: |
| **Train** | 2016-01-01 – 2023-12-31 | 58,420 | 58,440 |
| **Test** | 2024-01-01 – 2025-12-31 | 14,600 | 14,620 |

This chronological split ensures that no future information leaks into training. All preprocessing steps (imputation, encoding, scaling, feature selection) were **fit exclusively on the training split** and applied to test data without refitting.

**Cross-validation strategy:** `TimeSeriesSplit(n_splits=3)` on the training data was used for model stability estimation. This respects temporal ordering by always using earlier dates as the validation fold's training history.

---

## 11. Regression Task — Next-Day Maximum Temperature

**Target construction:** `target_next_day_tmax = groupby('city')['temperature_2m_max'].shift(-1)` ensures each row's features come only from information available up to the previous day for the same city.

**Evaluation metrics:** MAE (Mean Absolute Error), MSE (Mean Squared Error), RMSE (Root Mean Squared Error), R² Score.

### 11.1 Regression Model Comparison

| Model | 5-Fold Time-Aware CV RMSE (°C) | Train RMSE (°C) | Train R² | Test MAE (°C) | Test MSE | Test RMSE (°C) | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | `2.388 ± 0.049` | 2.383 | 0.9372 | 1.778 | 5.955 | 2.440 | 0.9372 |
| Random Forest Regressor | `2.314 ± 0.069` | 1.648 | 0.9700 | 1.672 | 5.381 | 2.320 | 0.9433 |
| HistGradientBoosting (Baseline) | `2.210 ± 0.058` | 2.051 | 0.9535 | 1.622 | 5.042 | 2.245 | 0.9468 |
| **HistGradientBoosting (Tuned)** | — | — | — | **1.5974** | **4.8896** | **2.2112** | **0.9484** |

Evaluation plots (residual distribution and predicted vs. actual scatter) are in `figures/regression_evaluation.png`.

### 11.2 Hyperparameter Tuning — Best Regression Model

**Best hyperparameters found by `GridSearchCV`:**
`max_iter=500`, `learning_rate=0.05`, `max_depth=None`, `min_samples_leaf=50`, `l2_regularization=0.5`

**Before vs. After Tuning:**

| Version | Test MAE | Test MSE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| Baseline HGB | 1.6215 | 5.0422 | 2.2455 | 0.9468 |
| **Tuned HGB** | **1.5974** | **4.8896** | **2.2112** | **0.9484** |

Tuning reduced Test RMSE by **0.034 °C** and improved R² from 0.9468 to 0.9484. The Random Forest showed higher Train R² (0.9700 vs. 0.9535) indicating more overfitting, while HGB generalized better to the held-out test years.

---

## 12. Classification Task — Rainy or Non-Rainy Day

**Target rule:** `target_is_rainy = 1 if precipitation_sum > 0 else 0`

**Excluded features:** `precipitation_sum`, `rain_sum`, `precipitation_hours`, `weather_code` — these directly encode or reveal the target and must not be used as inputs.

**Evaluation metrics:** Accuracy, Precision, Recall, F1-score, ROC-AUC; Confusion Matrix; ROC curves for all three models on the same axes.

### 12.1 Class Distribution

| Split | Non-Rainy (0) | Rainy (1) |
| :--- | :---: | :---: |
| Overall | 49.79% | 50.21% |
| Train (2016–2023) | 49.73% | 50.27% |
| Test (2024–2025) | 50.03% | 49.97% |

**City-level imbalance:** The global near-50/50 split masks strong city-level variation — Cairo and Dubai have fewer than 10% rainy days while Singapore and Reykjavik exceed 80% rainy days. This makes F1-score and ROC-AUC essential complements to raw accuracy.

### 12.2 Classification Model Comparison

| Model | 5-Fold Time-Aware CV AUC | Train Acc | Test Acc | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.9213 ± 0.0029` | 0.8376 | 0.8358 | 0.8454 | 0.8217 | 0.8333 | 0.9171 |
| Random Forest Classifier | `0.9379 ± 0.0036` | 0.9021 | 0.8540 | 0.8594 | 0.8462 | 0.8527 | 0.9367 |
| HistGradientBoosting (Baseline) | `0.9421 ± 0.0032` | 0.8814 | 0.8585 | 0.8712 | 0.8414 | 0.8560 | 0.9416 |
| **HistGradientBoosting (Tuned)** | — | — | **0.8627** | **0.8757** | **0.8451** | **0.8601** | **0.9433** |

ROC curves and the confusion matrix are in `figures/classification_evaluation.png`.

### 12.3 Hyperparameter Tuning — Best Classifier

**Best hyperparameters found by `GridSearchCV`:**
`max_iter=350`, `learning_rate=0.05`, `max_depth=8`, `min_samples_leaf=50`, `l2_regularization=2.0`

**Confusion Matrix — Tuned HGB Classifier (Test Set, 14,620 observations):**

| | Predicted Non-Rainy | Predicted Rainy |
| :--- | :---: | :---: |
| **Actual Non-Rainy** | 6,438 (TN) | 876 (FP) |
| **Actual Rainy** | 1,132 (FN) | 6,174 (TP) |

Verification: Accuracy = (6438 + 6174) / 14620 = **86.27%** ✓ | Precision = 6174 / 7050 = **87.57%** ✓ | Recall = 6174 / 7306 = **84.51%** ✓ | F1 = **0.8601** ✓

---

## 13. Model Evaluation and Comparison

### 13.1 Best Model Selection

- **Regression:** Tuned `HistGradientBoostingRegressor` — lowest test RMSE (`2.2112 °C`) and highest R² (`0.9484`). Ridge Regression was the simplest and most interpretable but showed higher RMSE (`2.440 °C`). Random Forest overfitted more (Train R² = 0.9700 vs. Test R² = 0.9433).
- **Classification:** Tuned `HistGradientBoostingClassifier` — highest F1 (`0.8601`) and ROC-AUC (`0.9433`). Logistic Regression was interpretable but lower-performing (ROC-AUC = 0.9171). Random Forest showed higher training accuracy (0.9021) with more overfitting.

### 13.2 Feature Importance and Drivers

Permutation importance was computed on the held-out test set for both tuned models (plot: `figures/feature_importance_and_errors.png`).

**Regression — top predictors:** `temperature_2m_max` (lag1) dominated with the largest permutation importance, followed by `city`, `temperature_2m_min` (lag1), `daylight_duration`, and `wind_direction_10m_dominant`. Yesterday's maximum temperature is the strongest single predictor of tomorrow's maximum, reflecting thermal persistence.

**Classification — top predictors:** `cloud_cover_mean`, `shortwave_radiation_sum`, and `daylight_duration` were the leading indicators of precipitation probability, followed by humidity and pressure variables. Temperature and location variables provided additional discrimination.

### 13.3 Geographic and Seasonal Performance

**Regression RMSE by season (tuned HGB, test set):**

| Season | RMSE (°C) |
| :--- | :---: |
| Autumn | 2.014 |
| Winter | 2.119 |
| Summer | 2.051 |
| **Spring** | **2.606** |

Spring had the highest regression error, reflecting unstable transitional weather with more day-to-day variability. Summer and Autumn were the most predictable seasons.

**Classification F1-score by season (tuned HGB, test set):**

| Season | F1-score |
| :--- | :---: |
| **Summer** | **0.8916** |
| Autumn | 0.8669 |
| Spring | 0.8482 |
| Winter | 0.8229 |

Summer rain events (monsoon-driven or convective) tend to be more persistent and easier to predict from cloud cover and humidity. Winter showed the lowest F1, partly because stratiform precipitation is harder to distinguish from dry spells using humidity and radiation alone.

**City-level observations:** Lagos had the lowest regression RMSE; New York the highest. Classification accuracy was highest for Singapore, Dubai, Cairo, and Mumbai (strongly skewed class distributions make majority-class predictions more reliable); lowest for New York (variable mid-latitude precipitation).

### 13.4 Limitations

1. **Reanalysis data:** Open-Meteo ERA5/IFS values are gridded atmospheric estimates, not direct weather-station readings. Localized convective storms, urban heat islands, and microclimatic rain-gauge spikes are spatially smoothed in reanalysis products.
2. **Single-step lag only:** The baseline models used only 1-day lags; multi-day synoptic persistence was not fully captured until the advanced techniques in Section 16.
3. **City-level heterogeneity:** Models trained on a global mixed-climate dataset perform differently per city; a city-specific model could improve local accuracy at the cost of generality.

---

## 14. Final Deliverables

| File / Folder | Description |
| :--- | :--- |
| `01_data_collection.py` | Open-Meteo API collection script (20 cities, 2016–2025) |
| `Weather_Data_Analysis_and_Prediction.ipynb` | Fully executed notebook with Markdown documentation (Sections 1–16) |
| `Final_Project_Report.md` | This report — methodology, findings, interpretations, limitations |
| `Advanced_Techniques_Slides.md` | Slide notes and before/after tables for the two advanced techniques |
| `requirements.txt` | Python package dependencies |
| `data/city_coordinates.csv` | 20-city location and metadata reference table |
| `data/api_metadata.json` | API parameters, units, variables, and collection log |
| `data/raw_api_responses/` | Original raw JSON responses per city |
| `data/weather_raw_combined.csv` | Raw combined dataset (73,060 × 24) |
| `data/weather_artificial_missing.csv` | Working copy with ~5% artificially introduced missing values |
| `data/weather_cleaned.csv` | Imputed working dataset (zero missing values) |
| `figures/` | 14 exported plots covering EDA, skewness, outliers, evaluation, and advanced techniques |
| `Final_Project_Report.pdf` | PDF export of this report |

---

## 15. References

- Open-Meteo Historical Weather API Documentation: https://open-meteo.com/en/docs/historical-weather-api
- Open-Meteo General API Documentation: https://open-meteo.com/en/docs
- Open-Meteo OpenAPI Specification: https://github.com/open-meteo/open-meteo/blob/main/openapi/historical-weather.yml
- Open-Meteo Data Licence and Terms (CC BY 4.0): https://open-meteo.com/en/features

*All historical weather data used in this project was retrieved from Open-Meteo (ERA5/IFS reanalysis) and is used under the CC BY 4.0 licence. Appropriate attribution to Open-Meteo is provided throughout this report.*

---

## 16. Advanced Techniques

Both techniques were chosen based on direct evidence from the EDA and the nature of the dataset. At least one (rolling-window features) directly changes the features used by the models.

### 16.1 Technique 1: Cyclical Encoding

**Motivation from the data:** `wind_direction_10m_dominant` is measured in degrees (0–360°). A raw numeric encoding treats 1° and 359° as far apart when they represent nearly the same wind direction. Similarly, `day_of_year` and `month` wrap from December to January — day 365 and day 1 are adjacent, but a raw integer encoding places them at opposite ends of the range. These artificial discontinuities can bias linear models and distance-based learners.

**Technique applied:** Each wrap-around variable was replaced by two new features using its sine and cosine:
```
wind_dir_sin = sin(2π × wind_direction / 360)
wind_dir_cos = cos(2π × wind_direction / 360)
day_sin      = sin(2π × day_of_year / 366)
day_cos      = cos(2π × day_of_year / 366)
month_sin    = sin(2π × month / 12)
month_cos    = cos(2π × month / 12)
```
This maps the full cycle onto a unit circle, so the ends meet smoothly. The 6 raw columns were replaced by 6 sine/cosine pairs.

**Before-and-after comparison (2024–2025 test set):**

| Model / Metric | Before Cyclical | After Cyclical | Change |
| :--- | :---: | :---: | :---: |
| Ridge Regression — Test RMSE (°C) | 2.4403 | 2.4238 | −0.0164 |
| HGB Regression — Test RMSE (°C) | 2.2430 | 2.2417 | −0.0013 |
| Logistic Regression — Test ROC-AUC | 0.9171 | 0.9180 | +0.0009 |
| HGB Classification — Test ROC-AUC | 0.9417 | 0.9431 | +0.0014 |

Cyclical encoding plots are in `figures/adv_cyclical_encoding.png`.

**What changed:** The benefit was most visible for Ridge Regression (−0.0164 °C RMSE), consistent with a linear model that could not previously handle the 359°→1° boundary. HGB, being tree-based, showed smaller gains since trees can implicitly partition circular variables, but still improved.

### 16.2 Technique 2: Causal Multi-Day Rolling-Window Features

**Motivation from the data:** Weather systems — fronts, heatwaves, monsoon spells, and high-pressure blocks — persist across multiple days. A single 1-day lag may not fully capture this synoptic persistence. A 3-day or 7-day rolling average of temperature, humidity, or cloud cover for the same city carries richer contextual information without using any future observations.

**Technique applied:** Strictly backward-looking rolling statistics were computed per city using a closed-on-the-left window (`min_periods=1`):
- **For regression** (predicting day *t+1*): rolling 3-day and 7-day mean of temperature, humidity, radiation, and cloud cover over days *t−2* to *t* (or *t−6* to *t*); 7-day temperature volatility (rolling std).
- **For classification** (predicting day *t*): rolling 3-day and 7-day mean using only days *t−3* to *t−1* (or *t−7* to *t−1*) to avoid using same-day information.

All rolling statistics were grouped by city so no city's history enters another city's features.

**Before-and-after comparison (2024–2025 test set, cyclical encoding included in both):**

| Task / Metric | Before (Baseline) | After (Cyclical + Rolling) | Improvement |
| :--- | :---: | :---: | :---: |
| Regression — Test RMSE (°C) | 2.2430 | 2.2398 | −0.0032 |
| Regression — Test MAE (°C) | 1.6204 | 1.6179 | −0.0025 |
| Regression — Test R² | 0.9470 | 0.9471 | +0.0001 |
| Classification — Test F1 | 0.8585 | 0.8608 | +0.0023 |
| Classification — Test ROC-AUC | 0.9417 | 0.9444 | +0.0027 |

Rolling-window feature plots are in `figures/adv_rolling_features.png`.

**What changed:** Rolling features consistently improved both tasks on the held-out test years. The comparison includes cyclical encoding in both conditions, so the improvement is attributable to the rolling features specifically. Classification benefited more (ROC-AUC +0.0027) because multi-day moisture and cloud-cover persistence is a strong predictor of ongoing rainy periods. Improvements are small but consistent, evaluated on two fully unseen calendar years.

> **Note:** The Section 16 results above measure a controlled feature-engineering experiment starting from the same baseline as Section 11/12. They should not be mixed with the tuned-model results reported in Sections 11 and 12; those represent the final best models after separate hyperparameter optimisation.
