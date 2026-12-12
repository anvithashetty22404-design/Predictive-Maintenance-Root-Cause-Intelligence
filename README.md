# Predictive Maintenance and Root-Cause Intelligence

An AI-powered predictive maintenance application for estimating equipment health, detecting anomalies, predicting machine failures, and explaining influential sensor inputs.

## Key Features

- Remaining Useful Life (RUL) prediction using an LSTM model.
- Engine anomaly detection using Isolation Forest.
- Sensor influence analysis using SHAP.
- Machine failure prediction using AI4I 2020.
- Custom industrial sensor-data analysis.
- Unified analysis report.
- Interactive Streamlit application.

## System Architecture

### 1. NASA C-MAPSS Pipeline
- LSTM-based RUL prediction.
- Engine anomaly detection.
- Engine health assessment.
- SHAP-based sensor influence analysis.

### 2. AI4I 2020 Pipeline
- Machine failure probability estimation.
- Failure classification.
- Failure-type predictions.
- Current configuration disables RNF prediction.

### 3. Custom Industrial Pipeline
- Accepts custom industrial sensor data.
- Detects unusual sensor behaviour.
- Supports labelled failure prediction or unlabelled anomaly detection, depending on the input.

### 4. Unified Reporting
The application combines the available analysis results into a unified report.

**Important:** NASA C-MAPSS and AI4I 2020 are separate datasets. They do not represent measurements from the same physical machine.

## Model Evaluation

### NASA C-MAPSS FD001

| Metric | Test Result |
|---|---:|
| MAE | 16.691 |
| RMSE | 23.099 |
| NASA Score | 7200.977 |

### AI4I 2020

| Metric | Test Result |
|---|---:|
| Accuracy | 96.30% |
| Precision | 47.46% |
| Recall | 82.35% |
| F1-score | 60.22% |
| PR-AUC | 0.824 |

The failure prediction model uses a classification threshold of 0.3023. Precision and recall should be considered together because machine failure data is imbalanced.

### Custom Industrial Sample

- Sample size: 1,000 rows.
- Sensor features used: 12.
- Detected anomalies: 157.
- Normal observations: 843.

These are sample anomaly-detection results, not measured classification accuracy. Ground-truth labels are needed to evaluate predictive accuracy.

For detailed metrics and limitations, see `reports/model_evaluation.md`.

## Explainability

SHAP is used to identify sensor inputs that influence model predictions. Feature influence does not establish physical causation.

## Technologies

- Python
- PyTorch
- Scikit-learn
- LSTM
- Isolation Forest
- SHAP
- Pandas
- NumPy
- Streamlit
- Google Colab

## Project Structure

```text
Predictive-Maintenance-Root-Cause-Intelligence/
|
|-- app.py
|-- requirements.txt
|-- architecture_diagram.png
|-- README.md
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- models/
|-- outputs/
|-- reports/
|-- src/
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/anvithashetty22404-design/Predictive-Maintenance-Root-Cause-Intelligence.git
cd Predictive-Maintenance-Root-Cause-Intelligence
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the Streamlit application:

```bash
streamlit run app.py
```

## Validation

The following workflows have been manually tested:

- NASA RUL prediction.
- Engine anomaly detection.
- SHAP sensor explanations.
- AI4I machine failure prediction.
- Custom industrial sensor analysis.
- Unified report generation.
- Runtime restart and file-loading checks.

These are workflow checks, not a claim that every possible input or deployment condition has been tested.

## Limitations

- NASA C-MAPSS and AI4I 2020 are independent datasets.
- AI4I failure prediction has a precision-recall trade-off.
- RNF prediction is currently disabled.
- Unlabelled industrial anomaly detection cannot provide classification accuracy.
- Real industrial deployment requires additional validation using representative operational data.

## Future Scope

- Real-time sensor integration.
- Industrial IoT connectivity.
- Automated maintenance alerts.
- Further validation with real industrial equipment.

## Author

Developed as an AI/ML engineering portfolio project.


## 🚀 Live Demo

**Try the deployed application here:**

[Predictive Maintenance & Root-Cause Intelligence – Live App](https://predictive-maintenance-root-cause-intelligence-elrte9wag5au5ag.streamlit.app/)

Explore three independent workflows:
- NASA C-MAPSS – Remaining Useful Life and engine health analysis.
- AI4I 2020 – Machine failure prediction.
- Custom Industrial – Sensor-based anomaly analysis.
