
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap
import joblib
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

SENSOR_COLUMNS = [
    "sensor2", "sensor3", "sensor4", "sensor6", "sensor7",
    "sensor8", "sensor9", "sensor11", "sensor12", "sensor13",
    "sensor14", "sensor15", "sensor17", "sensor20", "sensor21"
]

class LSTM_RUL_Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(15, 64, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

scaler = joblib.load(PROJECT / "models/sensor_scaler.pkl")

model = LSTM_RUL_Predictor().to(device)
model.load_state_dict(torch.load(
    PROJECT / "models/best_lstm_rul.pth",
    map_location=device,
    weights_only=True
))
model.eval()

sequence_data = np.load(
    PROJECT / "data/processed/lstm_sequences.npz"
)

background = torch.tensor(
    sequence_data["X_train"][:50],
    dtype=torch.float32
).to(device)

explainer = shap.GradientExplainer(model, background)


def explain_rul(sensor_data):
    if not isinstance(sensor_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if not set(SENSOR_COLUMNS).issubset(sensor_data.columns):
        raise ValueError("Required sensor columns are missing.")

    if len(sensor_data) != 30:
        raise ValueError("Exactly 30 sensor readings are required.")

    values = sensor_data[SENSOR_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Sensor readings contain invalid values.")

    scaled = scaler.transform(
        pd.DataFrame(values, columns=SENSOR_COLUMNS)
    )

    sample = torch.tensor(
        scaled[np.newaxis, :, :],
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        prediction = model(sample).item()

    shap_values = explainer.shap_values(sample)
    contributions = np.array(shap_values).squeeze(-1)[0]

    result = pd.DataFrame({
        "Sensor": SENSOR_COLUMNS,
        "Importance": np.abs(contributions).mean(axis=0),
        "Contribution": contributions.sum(axis=0)
    }).sort_values("Importance", ascending=False)

    return {
        "Predicted_RUL": round(max(0, prediction), 2),
        "Top_Sensors": result.head(5).to_dict("records"),
        "All_Sensor_Contributions": result.to_dict("records")
    }
