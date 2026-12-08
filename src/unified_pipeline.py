
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
SRC = PROJECT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from root_cause import diagnose_engine
from predict_failure import predict_failure


def analyze_cmapss(sensor_data):
    """Analyze NASA C-MAPSS sensor readings."""

    diagnosis = diagnose_engine(sensor_data)

    return {
        "data_source": "NASA C-MAPSS",
        "prediction_type": "Remaining Useful Life and Engine Health",
        "results": diagnosis
    }


def analyze_ai4i(machine_data):
    """Analyze AI4I machine readings."""

    predictions = predict_failure(machine_data)

    failure_count = int(
        (predictions["Failure_Prediction"] == "Failure").sum()
    )

    return {
        "data_source": "AI4I",
        "prediction_type": "Machine Failure",
        "total_records": len(predictions),
        "predicted_failures": failure_count,
        "predicted_normal": len(predictions) - failure_count,
        "failure_results": predictions.to_dict(orient="records")
    }


def generate_machine_health_report(
    cmapss_data=None,
    ai4i_data=None
):
    """Combine available prediction results into one report."""

    if cmapss_data is None and ai4i_data is None:
        raise ValueError("Provide NASA C-MAPSS or AI4I sensor data.")

    report = {
        "project": "Predictive Maintenance and Root-Cause Intelligence",
        "analyses": {}
    }

    if cmapss_data is not None:
        report["analyses"]["engine_health"] = analyze_cmapss(
            cmapss_data
        )

    if ai4i_data is not None:
        report["analyses"]["failure_prediction"] = analyze_ai4i(
            ai4i_data
        )

    return report
