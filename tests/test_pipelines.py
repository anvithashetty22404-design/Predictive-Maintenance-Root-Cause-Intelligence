
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def create_sample_ai4i_data(rows=20):
    """Create synthetic AI4I sensor data for portable tests."""
    rng = np.random.default_rng(42)

    air_temp = rng.uniform(295, 305, rows)

    return pd.DataFrame({
        "Type": rng.choice(["L", "M", "H"], rows),
        "Air temperature [K]": air_temp,
        "Process temperature [K]": air_temp + rng.uniform(8, 12, rows),
        "Rotational speed [rpm]": rng.integers(1200, 2900, rows),
        "Torque [Nm]": rng.uniform(10, 70, rows),
        "Tool wear [min]": rng.integers(0, 251, rows)
    })

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

def test_rul_prediction():
    from predict_rul import predict_rul, SENSOR_COLUMNS, WINDOW_SIZE

    data = pd.DataFrame(
        np.ones((WINDOW_SIZE, len(SENSOR_COLUMNS)), dtype=np.float32),
        columns=SENSOR_COLUMNS
    )

    result = predict_rul(data)

    assert isinstance(result, (int, float, np.number))
    assert np.isfinite(result)
    assert result >= 0


def test_rul_rejects_invalid_input():
    from predict_rul import predict_rul

    with pytest.raises(TypeError):
        predict_rul(np.ones((30, 15)))


def test_engine_health():
    from engine_health import assess_engine_health
    from predict_rul import SENSOR_COLUMNS, WINDOW_SIZE

    data = pd.DataFrame(
        np.ones((WINDOW_SIZE, len(SENSOR_COLUMNS)), dtype=np.float32),
        columns=SENSOR_COLUMNS
    )

    result = assess_engine_health(data)

    assert "Predicted_RUL" in result
    assert "Anomaly_Status" in result
    assert result["Anomaly_Status"] in ["Normal", "Anomaly"]
    assert np.isfinite(result["Anomaly_Score"])


def test_ai4i_failure_prediction():
    from predict_failure import predict_failure

    data = create_sample_ai4i_data(20)
    result = predict_failure(data.head(20))

    assert len(result) == 20
    assert "Failure_Probability" in result.columns
    assert "Failure_Prediction" in result.columns
    assert result["Failure_Probability"].between(0, 1).all()
    assert result["Failure_Prediction"].isin(["Failure", "Normal"]).all()


def test_custom_anomaly_detection():
    from custom_industrial import analyze_custom_industrial

    rng = np.random.default_rng(42)
    data = pd.DataFrame({
        "sensor_a": rng.normal(10, 1, 100),
        "sensor_b": rng.normal(20, 2, 100)
    })

    result = analyze_custom_industrial(data)

    assert result["mode"] == "Unlabelled anomaly detection"
    assert result["total_records"] == 100
    assert result["anomalies_detected"] + result["normal_records"] == 100


def test_unified_ai4i_report():
    from unified_pipeline import generate_machine_health_report

    data = create_sample_ai4i_data(20).head(20)
    report = generate_machine_health_report(ai4i_data=data)

    assert "failure_prediction" in report["analyses"]
    analysis = report["analyses"]["failure_prediction"]
    assert analysis["total_records"] == 20
    assert analysis["predicted_failures"] + analysis["predicted_normal"] == 20


def test_unified_report_rejects_empty_input():
    from unified_pipeline import generate_machine_health_report

    with pytest.raises(ValueError):
        generate_machine_health_report()
