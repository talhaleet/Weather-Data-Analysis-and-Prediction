# Weather Data Analysis and Prediction

> **BSE Fall 2023 – Data Science Semester Project** | End-to-end API data collection, EDA, preprocessing, and supervised machine learning across **20 global cities** and **10 years (2016–2025)** of daily historical weather data (**73,060 records**).

<p align="center">
  <img src="assets/banner.png" width="100%" alt="Weather Landscape Banner"/>
</p>

## Overview

This project retrieves daily historical weather observations from the **Open-Meteo Historical Weather API** (ERA5/IFS reanalysis) and builds leakage-free, time-aware machine learning pipelines for two supervised tasks:

1. **Regression:** Predicting **next-day maximum temperature** (`°C`) using prior-day observations, lagged features, and location/date context.
2. **Classification:** Predicting **Rainy vs. Non-Rainy days** (`precipitation_sum > 0`) strictly without target-leaking precipitation or weather-code variables.

## Key Results (Chronological Test Set: 2024–2025)

| Task | Best Model | Test Metrics | Time-Aware CV (2016–2023) |
| :--- | :--- | :--- | :--- |
| **Regression** (Next-Day Max Temp) | Tuned `HistGradientBoostingRegressor` | **RMSE:** `2.2112 °C` \| **MAE:** `1.5974 °C` \| **R²:** `0.9484` | `2.210 ± 0.058 °C` (baseline HGB) |
| **Classification** (Rainy vs. Non-Rainy) | Tuned `HistGradientBoostingClassifier` | **Acc:** `86.27%` \| **F1:** `0.8601` \| **ROC-AUC:** `0.9433` | `0.9421 ± 0.0032` AUC (baseline HGB) |

**Advanced Techniques (Before → After on 2024–2025 Test Set):**
- **Cyclical Encoding** (`sin`/`cos` for wind direction, day of year, month): Improved Ridge RMSE (`2.4403 → 2.4238 °C`), Logistic ROC-AUC (`0.9171 → 0.9180`), and HGB ROC-AUC (`0.9417 → 0.9431`).
- **Causal Rolling-Window Features** (3-day & 7-day per-city stats + cyclical): Improved HGB Regression RMSE (`2.2430 → 2.2398 °C`) and HGB Classification ROC-AUC (`0.9417 → 0.9444`) & F1 (`0.8585 → 0.8608`).

Slide-ready rationale, before/after metrics, and speaker notes for these techniques are in [Advanced_Techniques_Slides.md](Advanced_Techniques_Slides.md).

## Repository Structure

```text
Weather-Data-Analysis-and-Prediction/
├── 01_data_collection.py                      # Open-Meteo API collection script (20 cities, 2016–2025)
├── Weather_Data_Analysis_and_Prediction.ipynb # Executed notebook (Sections 1–16 with Markdown docs)
├── Final_Project_Report.md                    # Complete project report (methodology, findings, limitations)
├── requirements.txt                           # Python dependencies
├── data/
│   ├── city_coordinates.csv                   # 20-city location & metadata reference table
│   ├── api_metadata.json                      # API parameters, units, and collection log
│   ├── raw_api_responses/                     # Original raw JSON responses per city
│   ├── weather_raw_combined.csv               # Raw combined dataset (73,060 × 24)
│   ├── weather_artificial_missing.csv         # Working copy with ~5% artificial missing values
│   └── weather_cleaned.csv                    # Imputed working dataset
├── figures/                                   # 14 exported EDA, diagnostics, and evaluation plots
└── WeatherDataAnalysisandPrediction.pdf       # Project specification
```

## Quick Start

```bash
git clone https://github.com/talhaleet/Weather-Data-Analysis-and-Prediction.git
cd Weather-Data-Analysis-and-Prediction

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

# (Optional) Re-fetch dataset from Open-Meteo API
python 01_data_collection.py

# Open the executed analysis notebook
jupyter notebook Weather_Data_Analysis_and_Prediction.ipynb
```

## Team Members

| Student ID | Name |
| :--- | :--- |
| `BSEF23M502` | Iraj Fatima |
| `BSEF23M519` | Daniyal Karamat |
| `BSEF23M523` | Muhammad Talha |
| `BSEF23M527` | Sajjal Fatima |

## Data Source & Attribution

Historical weather data is provided by [Open-Meteo.com](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 / IFS reanalysis) under the [CC BY 4.0](https://open-meteo.com/en/features) license. Reanalysis values represent gridded atmospheric estimates rather than direct point weather-station measurements.
