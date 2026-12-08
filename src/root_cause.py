
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from engine_health import assess_engine_health
from explain_rul import explain_rul


def diagnose_engine(sensor_data):

    health = assess_engine_health(sensor_data)
    explanation = explain_rul(sensor_data)

    rul = health["Predicted_RUL"]

    if rul <= 30 or health["Anomaly_Status"] == "Anomaly":
        status = "Needs Attention"
    elif rul <= 100:
        status = "Warning"
    else:
        status = "Healthy"

    return {
        "Predicted_RUL": rul,
        "Anomaly_Status": health["Anomaly_Status"],
        "Anomaly_Score": health["Anomaly_Score"],
        "Health_Status": status,
        "Top_Influential_Sensors": explanation["Top_Sensors"]
    }
