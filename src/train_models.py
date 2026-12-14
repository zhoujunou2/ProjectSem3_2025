"""Fit and compare a linear-regression baseline and a small LSTM forecaster.

Both models receive the previous 12 hours (24 samples at 30-minute intervals)
and predict soil moisture and temperature 12 hours (24 samples) ahead.  The
linear model is the simple baseline required by the assignment; the LSTM is the
lightweight deep model.
"""
import copy
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from config import (
    FIG_DIR,
    HISTORY_CSV,
    HORIZON,
    LOOKBACK,
    METRICS_CSV,
    MODEL_DIR,
    MODEL_PATH,
    PREDICTIONS_CSV,
    PROCESSED_CSV,
    SCALER_JSON,
    SEED,
    TARGETS,
    TARGET_UNITS,
    TRAIN_END_INDEX,
    VALID_LAST_N,
)

torch.manual_seed(SEED)
np.random.seed(SEED)


class LSTMRegressor(nn.Module):
    """A small LSTM that forecasts two targets from a 12-hour window.

    The hidden state at the final step is concatenated with the last observed
    moisture/temperature values and the sine/cosine encoding of the *target*
    timestamp.  The output head predicts the change from the last observation
    (a residual/persistence skip connection), so the model can adapt to the
    current moisture level instead of relying only on the hidden state; the
    target-time features tell it which time of day it is forecasting for.  The
    network remains very small.
    """

    def __init__(self, input_size: int, hidden_size: int = 32, num_targets: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        # hidden state + last moisture/temperature + target-time sin/cos
        self.head = nn.Linear(hidden_size + 2 + 2, num_targets)

    def forward(self, x, target_time_features):
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        last_hidden = self.dropout(last_hidden)
        last_observation = x[:, -1, :2]
        combined = torch.cat([last_hidden, last_observation, target_time_features], dim=1)
        # Residual parameterisation: start from persistence (the last observed
        # values) and learn the 12-hour change.  This is important for the short
        # two-day dataset, where a plain LSTM head tends to collapse towards the
        # training-set mean instead of extrapolating the latest moisture level.
        return last_observation + self.head(combined)


def build_windows(features, timestamps, lookback, horizon):
    """Return valid forecast origins, input windows, targets and time features."""
    n = len(features)
    hours = timestamps.dt.hour.to_numpy() + timestamps.dt.minute.to_numpy() / 60.0
    sin_hour = np.sin(2.0 * np.pi * hours / 24.0)
    cos_hour = np.cos(2.0 * np.pi * hours / 24.0)
    features_with_time = np.column_stack([features, sin_hour, cos_hour]).astype(np.float32)

    origins = np.arange(lookback - 1, n - horizon)
    windows = np.stack([features_with_time[o - lookback + 1 : o + 1] for o in origins])
    targets = np.stack(
        [
            [features[o + horizon, 0], features[o + horizon, 1]]
            for o in origins
        ]
    ).astype(np.float32)
    target_time = np.stack(
        [[sin_hour[o + horizon], cos_hour[o + horizon]] for o in origins]
    ).astype(np.float32)
    return origins, windows, targets, target_time


def inverse_scale(values, scaler_info, target_name):
    lo = scaler_info[target_name]["min"]
    hi = scaler_info[target_name]["max"]
    return lo + values * (hi - lo)


def regression_metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_CSV, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    scaler_info = json.loads(SCALER_JSON.read_text(encoding="utf-8"))

    model_features = df[["soil_moisture_norm", "temperature_norm"]].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"]

    origins, windows, targets, target_time = build_windows(
        model_features, timestamps, LOOKBACK, HORIZON
    )

    # Training targets must stay inside the training rows (rows 0..TRAIN_END_INDEX-1).
    train_last_origin = TRAIN_END_INDEX - 1 - HORIZON
    train_mask = origins <= train_last_origin
    test_mask = ~train_mask

    print(f"Origins: {len(origins)} total, {int(train_mask.sum())} train, {int(test_mask.sum())} test")
    print(f"Test target period: {timestamps.iloc[train_last_origin + 1 + HORIZON]} .. {timestamps.iloc[-1]}")

    # ------------------------------------------------------------------
    # Baseline: multi-output linear regression on content at forecast origin
    # plus target-time and origin-time daily harmonics.
    # ------------------------------------------------------------------
    hours = timestamps.dt.hour.to_numpy() + timestamps.dt.minute.to_numpy() / 60.0
    sin_hour = np.sin(2.0 * np.pi * hours / 24.0)
    cos_hour = np.cos(2.0 * np.pi * hours / 24.0)
    linear_x = np.column_stack(
        [
            model_features[origins, 0],
            model_features[origins, 1],
            sin_hour[origins],
            cos_hour[origins],
            target_time[:, 0],
            target_time[:, 1],
        ]
    )
    linear_model = LinearRegression()
    linear_model.fit(linear_x[train_mask], targets[train_mask])
    linear_pred_norm = linear_model.predict(linear_x[test_mask])

    # ------------------------------------------------------------------
    # LSTM: hold out the last portion of the training origins for validation.
    # ------------------------------------------------------------------
    train_origins = np.where(train_mask)[0]
    val_count = min(VALID_LAST_N, max(1, len(train_origins) // 5))
    fit_idx = train_origins[:-val_count]
    val_idx = train_origins[-val_count:]

    def make_loader(index_array, shuffle):
        dataset = TensorDataset(
            torch.from_numpy(windows[index_array]),
            torch.from_numpy(target_time[index_array]),
            torch.from_numpy(targets[index_array]),
        )
        return DataLoader(dataset, batch_size=16, shuffle=shuffle)

    train_loader = make_loader(fit_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)

    model = LSTMRegressor(input_size=windows.shape[2])
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
    max_epochs = 400
    patience = 50

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_train = 0.0
        for xb, tfb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb, tfb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_train += loss.item() * len(yb)

        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for xb, tfb, yb in val_loader:
                pred = model(xb, tfb)
                running_val += criterion(pred, yb).item() * len(yb)

        train_loss = running_train / len(fit_idx)
        val_loss = running_val / len(val_idx)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    print(f"LSTM best epoch: {best_epoch}, validation MSE: {best_val:.6f}")

    model.eval()
    test_indices = np.where(test_mask)[0]
    with torch.no_grad():
        lstm_pred_norm = model(
            torch.from_numpy(windows[test_indices]),
            torch.from_numpy(target_time[test_indices]),
        ).numpy()

    # ------------------------------------------------------------------
    # Convert predictions back to physical units and evaluate.
    # ------------------------------------------------------------------
    y_test_norm = targets[test_indices]
    actual_physical = {
        name: inverse_scale(y_test_norm[:, i], scaler_info, name)
        for i, name in enumerate(TARGETS)
    }
    linear_physical = {
        name: inverse_scale(linear_pred_norm[:, i], scaler_info, name)
        for i, name in enumerate(TARGETS)
    }
    lstm_physical = {
        name: inverse_scale(lstm_pred_norm[:, i], scaler_info, name)
        for i, name in enumerate(TARGETS)
    }

    metric_rows = []
    for model_name, predictions in [("Linear regression", linear_physical), ("LSTM", lstm_physical)]:
        for name in TARGETS:
            scores = regression_metrics(actual_physical[name], predictions[name])
            metric_rows.append(
                {
                    "model": model_name,
                    "target": name,
                    "rmse": scores["rmse"],
                    "mae": scores["mae"],
                    "r2": scores["r2"],
                    "unit": TARGET_UNITS[name],
                }
            )
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(METRICS_CSV, index=False)
    print("\nTest-set metrics (physical units):")
    print(metrics_df.round(4).to_string(index=False))

    # Save predictions for the report / later plotting.
    target_timestamps = timestamps.iloc[origins[test_indices] + HORIZON].to_numpy()
    prediction_df = pd.DataFrame(
        {
            "timestamp": target_timestamps,
            "soil_moisture_actual_pct": actual_physical["soil_moisture"],
            "soil_moisture_linear_pct": linear_physical["soil_moisture"],
            "soil_moisture_lstm_pct": lstm_physical["soil_moisture"],
            "temperature_actual_c": actual_physical["temperature"],
            "temperature_linear_c": linear_physical["temperature"],
            "temperature_lstm_c": lstm_physical["temperature"],
        }
    )
    prediction_df.to_csv(PREDICTIONS_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")

    # Save training history and model state.
    pd.DataFrame(history).to_csv(HISTORY_CSV, index=False)
    torch.save(model.state_dict(), MODEL_PATH)

    # ------------------------------------------------------------------
    # Figures.
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(prediction_df["timestamp"], prediction_df["soil_moisture_actual_pct"], "k-", lw=2, label="Actual (simulated)")
    axes[0].plot(prediction_df["timestamp"], prediction_df["soil_moisture_linear_pct"], "o--", ms=3, label="Linear regression")
    axes[0].plot(prediction_df["timestamp"], prediction_df["soil_moisture_lstm_pct"], "s-", ms=3, label="LSTM")
    axes[0].set_ylabel("Soil moisture (%)")
    axes[0].set_title("12-hour-ahead forecasts on the held-out test period")
    axes[0].legend(loc="best")
    axes[1].plot(prediction_df["timestamp"], prediction_df["temperature_actual_c"], "k-", lw=2, label="Actual (simulated)")
    axes[1].plot(prediction_df["timestamp"], prediction_df["temperature_linear_c"], "o--", ms=3, label="Linear regression")
    axes[1].plot(prediction_df["timestamp"], prediction_df["temperature_lstm_c"], "s-", ms=3, label="LSTM")
    axes[1].set_ylabel("Temperature (degC)")
    axes[1].set_xlabel("Target timestamp")
    axes[1].legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_predictions.png", dpi=150)
    plt.close(fig)

    hist_df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(hist_df["epoch"], hist_df["train_loss"], label="Train loss")
    ax.plot(hist_df["epoch"], hist_df["val_loss"], label="Validation loss")
    ax.axvline(best_epoch, color="0.5", ls="--", lw=1, label=f"Best epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (normalised targets)")
    ax.set_title("LSTM training and validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lstm_training_loss.png", dpi=150)
    plt.close(fig)

    print(f"\nWrote {METRICS_CSV}")
    print(f"Wrote {PREDICTIONS_CSV}")
    print(f"Wrote {MODEL_PATH}")
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
