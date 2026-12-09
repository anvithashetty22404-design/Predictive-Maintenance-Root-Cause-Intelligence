
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SRC = PROJECT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from root_cause import diagnose_engine
from predict_failure import predict_failure
from custom_industrial import analyze_custom_industrial


def analyze_cmapss(sensor_data):
    diagnosis = diagnose_engine(sensor_data)
    return {
        "data_source": "NASA C-MAPSS",
        "prediction_type": "Remaining Useful Life and Engine Health",
        "results": diagnosis
    }


def analyze_ai4i(machine_data):
    predictions = predict_failure(machine_data)
    failure_count = int(
        (predictions["Failure_Prediction"] == "Failure").sum()
    )

    return {
        "data_source": "AI4I 2020",
        "prediction_type": "Machine Failure",
        "total_records": len(predictions),
        "predicted_failures": failure_count,
        "predicted_normal": len(predictions) - failure_count,
        "failure_results": predictions.to_dict(orient="records")
    }


def analyze_custom(data, sensor_columns=None, label_column=None,
                   id_column=None, timestamp_column=None):
    return analyze_custom_industrial(
        data=data,
        sensor_columns=sensor_columns,
        label_column=label_column,
        id_column=id_column,
        timestamp_column=timestamp_column
    )


def generate_machine_health_report(
    cmapss_data=None,
    ai4i_data=None,
    custom_data=None,
    custom_sensor_columns=None,
    custom_label_column=None,
    custom_id_column=None,
    custom_timestamp_column=None
):
    if all(x is None for x in [cmapss_data, ai4i_data, custom_data]):
        raise ValueError("Provide NASA C-MAPSS, AI4I, or custom industrial data.")

    report = {
        "project": "Predictive Maintenance and Root-Cause Intelligence",
        "analyses": {}
    }

    if cmapss_data is not None:
        report["analyses"]["engine_health"] = analyze_cmapss(cmapss_data)

    if ai4i_data is not None:
        report["analyses"]["failure_prediction"] = analyze_ai4i(ai4i_data)

    if custom_data is not None:
        report["analyses"]["custom_industrial"] = analyze_custom(
            custom_data,
            sensor_columns=custom_sensor_columns,
            label_column=custom_label_column,
            id_column=custom_id_column,
            timestamp_column=custom_timestamp_column
        )

    return report
