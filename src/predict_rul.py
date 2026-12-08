
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

SENSOR_COLUMNS = [
    "sensor2", "sensor3", "sensor4", "sensor6", "sensor7",
    "sensor8", "sensor9", "sensor11", "sensor12", "sensor13",
    "sensor14", "sensor15", "sensor17", "sensor20", "sensor21"
]

WINDOW_SIZE = 30


class LSTM_RUL_Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=15,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


scaler = joblib.load(PROJECT / "models/sensor_scaler.pkl")

model = LSTM_RUL_Predictor()
model.load_state_dict(
    torch.load(
        PROJECT / "models/best_lstm_rul.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()


def predict_rul(sensor_data):
    if not isinstance(sensor_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [
        col for col in SENSOR_COLUMNS
        if col not in sensor_data.columns
    ]
    if missing:
        raise ValueError(f"Missing sensor columns: {missing}")

    if len(sensor_data) != WINDOW_SIZE:
        raise ValueError(
            f"Expected {WINDOW_SIZE} cycles, received {len(sensor_data)}."
        )

    features = sensor_data[SENSOR_COLUMNS].astype(np.float32)

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Sensor data contains missing or infinite values.")

    scaled = scaler.transform(features)

    sequence = torch.tensor(
        scaled, dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        prediction = model(sequence).item()

    return max(0.0, prediction)
