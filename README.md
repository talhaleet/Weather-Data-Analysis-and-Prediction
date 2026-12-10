Weather Data Analysis and Prediction

Data Science Semester Project | BSE Fall 2023

A Data Science project focused on collecting, analyzing, and predicting historical weather patterns using the Open-Meteo Historical Weather API and Machine Learning techniques.

Project Overview

This project aims to analyze historical weather data from 20 cities across different geographical regions using ten years of historical records (2016–2025).

The project involves collecting daily weather observations through the Open-Meteo Historical Weather API, constructing a structured dataset, performing data cleaning and preprocessing, conducting Exploratory Data Analysis (EDA), and developing supervised Machine Learning models.

Two major prediction tasks will be performed:

Regression: Predicting the next day's maximum temperature.

Classification: Classifying a day as Rainy or Non-Rainy.

Project Objectives

Collect historical daily weather data for 20 cities.

Build a structured dataset covering 2016–2025.

Perform data understanding, cleaning, and preprocessing.

Handle missing values and duplicate records.

Apply categorical encoding and numerical scaling.

Perform Exploratory Data Analysis (EDA).

Analyze skewness and detect outliers.

Apply feature selection and feature engineering.

Train and evaluate regression and classification models.

Compare model performance and identify the best-performing models.

Apply hyperparameter tuning and cross-validation.

Explore two additional advanced Data Science techniques.

Data Source

Open-Meteo Historical Weather API

API Documentation: https://open-meteo.com/en/docs/historical-weather-api

API Endpoint: https://archive-api.open-meteo.com/v1/archive

Data Collection Period: January 1, 2016 – December 31, 2025

Number of Cities: 20

Expected Dataset Size: Approximately 73,000 city-day records.

The dataset will contain geographical, date-related, temperature, precipitation, humidity, wind, and other available weather attributes.

Project Workflow

1. Data Collection

Retrieve historical weather data through the Open-Meteo API.

Collect daily weather records for 20 cities.

Combine individual city datasets into one structured CSV dataset.

2. Dataset Understanding

Inspect dataset dimensions and data types.

Generate descriptive statistical summaries.

Identify categorical and numerical attributes.

Examine missing values and duplicate records.

3. Data Cleaning and Preprocessing

Handle missing values using appropriate imputation techniques.

Identify and remove exact duplicate records where justified.

Apply One-Hot Encoding.

Apply Min-Max Normalization and Standardization.

4. Exploratory Data Analysis (EDA)

Histograms and box plots.

Scatter plots and line charts.

Bar charts and correlation heatmaps.

Weather pattern comparisons across cities and seasons.

5. Skewness and Outlier Analysis

Calculate feature skewness.

Apply suitable transformations where justified.

Detect outliers using at least two methods.

Investigate extreme weather observations.

6. Feature Engineering and Selection

Generate date-derived features.

Create lagged weather features.

Apply Forward Feature Selection.

Apply Backward Feature Elimination.

Prevent target leakage.

7. Regression Task: Next-Day Maximum Temperature

Predict the next day's maximum temperature using previous-day weather observations and suitable date and location attributes.

Evaluation metrics:

Mean Absolute Error (MAE)

Mean Squared Error (MSE)

Root Mean Squared Error (RMSE)

R² Score

8. Classification Task: Rainy or Non-Rainy Day

Classify each city-day observation into one of two categories:

Rainy (1): Daily precipitation greater than zero.

Non-Rainy (0): Daily precipitation equal to zero.

Evaluation metrics:

Accuracy

Precision

Recall

F1-Score

Confusion Matrix

ROC Curve and AUC

9. Model Evaluation

Compare three regression algorithms.

Compare three classification algorithms.

Perform time-aware cross-validation.

Apply hyperparameter tuning.

Analyze feature importance and model limitations.

Advanced Techniques

The project will explore two additional techniques:

Cyclical Encoding: Represent cyclical variables such as month, day of year, and wind direction using sine and cosine transformations.

Rolling-Window Features: Generate previous 3-day and 7-day weather statistics to capture weather patterns and trends.

Both techniques will be evaluated through before-and-after comparisons to understand their impact on the dataset and model performance.

Technologies and Libraries

Python

Jupyter Notebook

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn

Requests

Open-Meteo Historical Weather API

Team Members

Student ID

Name

BSEF23M502

Iraj Fatima

BSEF23M523

Muhammad Talha

BSEF23M519

Daniyal Karamat

BSEF23M527

Sajjal Fatima

Project Information

Course: Data Science

Project Type: Semester Group Project

Batch: BSE Fall 2023

Academic Session: 2026

Expected Deliverables

API data collection source code.

City-coordinate reference table.

Original raw weather dataset.

Dataset containing artificially introduced missing values.

Cleaned dataset and preprocessing pipeline.

Jupyter Notebooks documenting all project phases.

EDA visualizations.

Regression and classification model comparisons.

Evaluation metrics and model results.

Cross-validation and hyperparameter tuning results.

Final project report.

Installation and Setup

Clone the repository:

git clone https://github.com/YOUR-USERNAME/Weather-Data-Analysis-and-Prediction.git

Navigate to the project directory:

cd Weather-Data-Analysis-and-Prediction

Create a virtual environment:

python -m venv venv

Activate the environment on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Launch Jupyter Notebook:

jupyter notebook

Important Notes

All collected records must come from the actual API responses. No fabricated records should be included.

All preprocessing operations must avoid data leakage.

Use chronological train-test splitting for each city (80:20).

Artificial missing values must not be introduced into prediction targets or target-construction columns.

Every code section, output, table, and visualization must be followed by a Markdown explanation describing the methodology, results, and observations.

Acknowledge the limitations of reanalysis-based historical weather data.

References

Open-Meteo Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api

Open-Meteo General Documentation: https://open-meteo.com/en/docs

Open-Meteo API Specification: https://github.com/open-meteo/open-meteo/blob/main/openapi/historical-weather.yml

Weather Data Analysis and Prediction | Data Science Semester Project
