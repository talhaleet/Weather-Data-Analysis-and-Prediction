# Advanced Techniques — Presentation Notes

## Slide 1 — Why add advanced features?

**On-slide**
- Daily weather is continuous in time and often persists across several days.
- Ordinary numeric features can hide these patterns: `359°` and `1°` are close directions, while day 365 and day 1 are adjacent dates.
- We tested two feature-engineering techniques on the chronological 2024–2025 test set.

**Speaker notes**
Our goal was to represent the structure of weather more faithfully, not just add model complexity. We chose cyclical encoding to respect wrap-around in direction and calendar variables, and causal rolling windows to give models multi-day context. Both techniques use past or known calendar information; neither uses future observations.

## Slide 2 — Technique 1: Cyclical encoding

**On-slide**
- Replaced raw wind direction, day-of-year, and month with sine/cosine pairs.
- Removes the artificial boundary between 359° and 1°, December and January.
- Test-set results:

| Model / metric | Before | After cyclical encoding |
|---|---:|---:|
| Ridge regression RMSE | 2.4403 °C | 2.4238 °C |
| HGB regression RMSE | 2.2430 °C | 2.2417 °C |
| Logistic regression ROC-AUC | 0.9171 | 0.9180 |
| HGB classification ROC-AUC | 0.9417 | 0.9431 |

**Speaker notes**
We used sine and cosine so points near the end and start of a cycle map near each other in feature space. The biggest benefit here was for Ridge regression (the notebook reports a 0.0164 °C RMSE reduction); classification ROC-AUC also rose slightly. These are measurable but modest gains, rather than a dramatic change.

## Slide 3 — Technique 2: Causal rolling windows

**On-slide**
- Added per-city 3-day and 7-day rolling weather summaries; regression also used 7-day temperature volatility.
- Regression prediction for day *t+1* uses observations through day *t*; rain classification for day *t* uses only days *t−3* to *t−1* / *t−7* to *t−1*.
- Baseline → cyclical + rolling, same 2024–2025 test period:

| Task / metric | Before | After |
|---|---:|---:|
| HGB regression RMSE | 2.2430 °C | 2.2398 °C |
| HGB regression MAE | 1.6204 °C | 1.6179 °C |
| HGB regression R² | 0.9470 | 0.9471 |
| HGB classification F1 | 0.8585 | 0.8608 |
| HGB classification ROC-AUC | 0.9417 | 0.9444 |

**Speaker notes**
Weather systems such as fronts, heatwaves, and monsoon spells last multiple days. Rolling averages and volatility capture this persistence, while grouping by city prevents one location's history from entering another's features. The comparison is for cyclical encoding and rolling features together, so we should not attribute the entire change to rolling windows alone. Improvements are small, consistent, and evaluated on held-out future years.

## Slide 4 — What changed in evaluation?

**On-slide**
- Tuned HGB regression: RMSE `2.2455 → 2.2112 °C`; MAE `1.6215 → 1.5974 °C`; R² `0.9468 → 0.9484`.
- Tuned HGB classification: Accuracy `0.8585 → 0.8627`; F1 `0.8560 → 0.8601`; ROC-AUC `0.9416 → 0.9433`.
- Tuned classifier confusion matrix (true rows; predicted columns):
  - Non-rainy: `6,438` correct, `876` false alarms.
  - Rainy: `6,174` correct, `1,132` missed rainy days.

**Speaker notes**
Keep hyperparameter tuning separate from the Section 16 feature-engineering experiment. The confusion matrix makes the practical error types visible, while ROC-AUC summarizes discrimination across thresholds. The reported advanced-feature results are additional controlled comparisons; they are not the tuned model's final scores.
