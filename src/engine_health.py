
import joblib
import numpy as np
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from predict_rul import predict_rul, SENSOR_COLUMNS

anomaly_model = joblib.load(
    PROJECT / "models/isolation_forest.pkl"
)

def assess_engine_health(sensor_data):

    rul = predict_rul(sensor_data)

    latest_reading = sensor_data[SENSOR_COLUMNS].tail(1)

    anomaly_label = anomaly_model.predict(latest_reading)[0]
    anomaly_score = anomaly_model.decision_function(
        latest_reading
    )[0]

    return {
        "Predicted_RUL": round(rul, 2),
        "Anomaly_Status": "Anomaly" if anomaly_label == -1 else "Normal",
        "Anomaly_Score": round(float(anomaly_score), 4)
    }
