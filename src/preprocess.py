"""Denoise, normalise and summarise the simulated sensor data."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import (
    FIG_DIR,
    MEDIAN_WINDOW,
    PROCESSED_CSV,
    RAW_CSV,
    SCALER_JSON,
    STATS_CSV,
    TARGET_COLUMNS_CLEAN,
    TARGET_COLUMNS_NORM,
    TRAIN_END_INDEX,
)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV, parse_dates=["timestamp"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # 1) Denoising: a centred rolling median removes isolated spike outliers
    #    without changing the underlying drying trend too much.
    for raw_col, clean_col in [
        ("soil_moisture_pct", "soil_moisture_pct_clean"),
        ("temperature_c", "temperature_c_clean"),
    ]:
        df[clean_col] = (
            df[raw_col]
            .rolling(window=MEDIAN_WINDOW, center=True, min_periods=1)
            .median()
        )

    # 2) Normalisation to [0, 1] with min-max scaling (per variable).
    scaler_params = {}
    for short_name in ["soil_moisture", "temperature"]:
        clean_col = TARGET_COLUMNS_CLEAN[short_name]
        values = df[clean_col].to_numpy().reshape(-1, 1)
        scaler = MinMaxScaler(feature_range=(0.0, 1.0)).fit(values)
        df[TARGET_COLUMNS_NORM[short_name]] = scaler.transform(values).ravel()
        scaler_params[short_name] = {
            "min": float(scaler.data_min_[0]),
            "max": float(scaler.data_max_[0]),
        }

    # 3) Time split labels used later by the forecasting models.
    df["split"] = np.where(
        np.arange(len(df)) < TRAIN_END_INDEX, "train", "test"
    )

    # Save the processed table and the scaling parameters needed to convert
    # model predictions back to physical units.
    df.to_csv(PROCESSED_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")
    SCALER_JSON.write_text(json.dumps(scaler_params, indent=2), encoding="utf-8")

    # 4) Basic descriptive statistics (physical units, after denoising).
    stats = (
        df[["soil_moisture_pct_clean", "temperature_c_clean"]]
        .agg(["mean", "std", "min", "max", "median"])
        .T
        .reset_index()
    )
    stats.columns = ["variable", "mean", "std", "min", "max", "median"]
    stats.to_csv(STATS_CSV, index=False)
    print("Descriptive statistics (denoised, physical units):")
    print(stats.round(3).to_string(index=False))

    # 5) Figures for the report.
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(df["timestamp"], df["soil_moisture_pct"], color="0.75", lw=1.0, label="Raw (simulated)")
    axes[0].plot(df["timestamp"], df["soil_moisture_pct_clean"], color="tab:blue", lw=1.8, label="Median filtered (window=5)")
    axes[0].set_ylabel("Soil moisture (%)")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Synthetic data: raw versus median-filtered series")
    axes[1].plot(df["timestamp"], df["temperature_c"], color="0.75", lw=1.0, label="Raw (simulated)")
    axes[1].plot(df["timestamp"], df["temperature_c_clean"], color="tab:red", lw=1.8, label="Median filtered (window=5)")
    axes[1].set_ylabel("Temperature (degC)")
    axes[1].set_xlabel("Timestamp")
    axes[1].legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "denoising_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(df["timestamp"], df["soil_moisture_norm"], color="tab:blue", lw=1.8)
    axes[0].set_ylabel("Soil moisture (scaled)")
    axes[0].set_title("Min-max normalised data in [0, 1]")
    axes[1].plot(df["timestamp"], df["temperature_norm"], color="tab:red", lw=1.8)
    axes[1].set_ylabel("Temperature (scaled)")
    axes[1].set_xlabel("Timestamp")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "normalized_data.png", dpi=150)
    plt.close(fig)

    print(f"Wrote {PROCESSED_CSV}")
    print(f"Wrote {SCALER_JSON}")
    print(f"Wrote {STATS_CSV}")
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
