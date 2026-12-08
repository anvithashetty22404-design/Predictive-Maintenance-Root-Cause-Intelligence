# Predictive Maintenance and Root-Cause Intelligence

## Project Overview
An AI-powered predictive maintenance system combining Remaining Useful Life prediction, anomaly detection, machine failure prediction, and explainable AI.

## Key Features
- LSTM-based Remaining Useful Life prediction using NASA C-MAPSS.
- Isolation Forest-based anomaly detection.
- SHAP-based sensor influence analysis.
- AI4I 2020 machine failure prediction.
- Unified pipeline integrating both analysis paths.

## Architecture

1. NASA C-MAPSS Pipeline
   - RUL prediction
   - Anomaly detection
   - Engine health assessment
   - SHAP explanations

2. AI4I 2020 Pipeline
   - Failure probability estimation
   - Failure classification
   - Failure-type predictions

3. Unified Pipeline
   - Combines both analysis outputs into one report.
   - Uses two independent datasets, not measurements from the same physical machine.

## Technologies
Python, PyTorch, LSTM, Scikit-learn, Isolation Forest, SHAP, Pandas, NumPy, Google Colab.

## Project Structure
- data/raw
- data/processed
- models
- src
- reports
- restart_test.py

## Validation Results
- NASA RUL prediction: Successful
- Anomaly detection: Successful
- SHAP explanations: Successful
- AI4I failure prediction: Successful
- Unified integration: Successful
- Runtime restart test: Successful

Example tests:
- NASA predicted RUL: 5.05 cycles for one sample.
- AI4I: 10 of 10 selected actual failure records predicted as failures.

These are sample test results, not overall accuracy.

## Explainability
SHAP identifies influential sensor inputs. Model influence does not prove physical causation.

## Limitations
- NASA C-MAPSS and AI4I are separate datasets.
- Real industrial deployment requires further validation.
- The 10-record AI4I test is not a complete performance evaluation.

## Future Scope
- Real-time sensor integration
- Industrial IoT connectivity
- Maintenance alert dashboard
- Real-world industrial validation

## Author
Developed as an AI/ML engineering project.


## System Architecture

![System Architecture](architecture_diagram.png)
