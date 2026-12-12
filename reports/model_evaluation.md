# Model Evaluation Report

## 1. NASA C-MAPSS FD001 — RUL Prediction

Model: LSTM

| Metric | Test Result |
|---|---:|
| MAE | 16.691 |
| RMSE | 23.099 |
| NASA Score | 7200.977 |

The model estimates Remaining Useful Life from sequences of engine sensor readings.

## 2. AI4I 2020 — Machine Failure Prediction

Model: HistGradientBoostingClassifier

Classification threshold: 0.3023

| Metric | Test Result |
|---|---:|
| Accuracy | 0.9630 |
| Precision | 0.4746 |
| Recall | 0.8235 |
| F1-score | 0.6022 |
| PR-AUC | 0.8240 |

The dataset is imbalanced. The model's recall indicates its ability to identify failure cases, while its lower precision means some predicted failures may be false alarms.

RNF prediction is disabled in the current configuration. Its probability and prediction are represented as null values.

## 3. Custom Industrial Sensor Analysis

Sample evaluated: 1,000 rows.

- Sensor features used: 12.
- Anomalies detected: 157.
- Normal observations: 843.

These results describe anomaly detection on the sample. They do not establish predictive accuracy because ground-truth labels are unavailable for this evaluation.

## 4. Important Evaluation Notes

- NASA C-MAPSS and AI4I 2020 are separate datasets and separate prediction pipelines.
- Metrics from different datasets should not be directly compared.
- SHAP identifies influential model inputs; it does not prove physical causes.
- Results depend on the input data and model configuration.
- Real-world industrial deployment requires additional testing and validation.
