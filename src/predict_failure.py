
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

# Load deployment configuration and trained models
with open(ROOT / "outputs" / "ai4i_model_config.json") as f:
    CONFIG = json.load(f)

FAILURE_MODEL = joblib.load(
    ROOT / "models" / CONFIG["primary_failure_model"]
)

TYPE_MODEL = joblib.load(
    ROOT / "models" / "ai4i_failure_type_classifier.pkl"
)

FEATURES = CONFIG["features"]
FAILURE_THRESHOLD = CONFIG["failure_threshold"]
TYPE_THRESHOLDS = CONFIG["failure_type_thresholds"]
DISABLED_TYPES = CONFIG["disabled_failure_types"]

SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

FAILURE_TYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def prepare_features(data):
    """Validate raw sensor data and create model input features."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required = ["Type"] + SENSOR_COLUMNS
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data.empty:
        raise ValueError("Input dataset is empty.")

    df = data[required].copy()

    # Validate machine type
    df["Type"] = df["Type"].astype("string").str.strip().str.upper()

    invalid_types = df.loc[
        ~df["Type"].isin(["H", "L", "M"]), "Type"
    ].unique().tolist()

    if invalid_types:
        raise ValueError(f"Invalid machine Type values: {invalid_types}")

    # Convert sensor columns to numeric
    for col in SENSOR_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[SENSOR_COLUMNS].isna().any().any():
        raise ValueError("Sensor values contain missing or non-numeric data.")

    if not np.isfinite(df[SENSOR_COLUMNS].to_numpy()).all():
        raise ValueError("Sensor values must be finite numbers.")

    # One-hot encode machine type
    type_encoded = pd.DataFrame(
        {
            "Type_H": (df["Type"] == "H").astype(int),
            "Type_L": (df["Type"] == "L").astype(int),
            "Type_M": (df["Type"] == "M").astype(int)
        },
        index=df.index
    )

    X = pd.concat(
        [df[SENSOR_COLUMNS], type_encoded],
        axis=1
    )

    # Enforce the exact training feature order
    X = X[FEATURES]

    return X


def predict_failure(data):
    """Predict machine failure and possible failure types."""

    X = prepare_features(data)

    failure_probabilities = FAILURE_MODEL.predict_proba(X)[:, 1]

    failure_predictions = (
        failure_probabilities >= FAILURE_THRESHOLD
    ).astype(int)

    # Multi-label failure-type probabilities
    type_probabilities = TYPE_MODEL.predict_proba(X)

    results = pd.DataFrame(index=data.index)

    results["Failure_Probability"] = failure_probabilities
    results["Failure_Prediction"] = np.where(
        failure_predictions == 1,
        "Failure",
        "Normal"
    )

    for i, failure_type in enumerate(FAILURE_TYPES):
        if failure_type in DISABLED_TYPES:
            results[f"{failure_type}_Probability"] = np.nan
            results[f"{failure_type}_Prediction"] = False
            continue

        probabilities = type_probabilities[i][:, 1]

        threshold = TYPE_THRESHOLDS[failure_type]

        type_predictions = (
            (probabilities >= threshold)
            & (failure_predictions == 1)
        )

        results[f"{failure_type}_Probability"] = probabilities
        results[f"{failure_type}_Prediction"] = type_predictions

    return results.reset_index(drop=True)
