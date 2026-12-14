"""Generate the synthetic temperature / soil-moisture dataset.

The data are synthetic.  They are generated because the project kit currently
has no ADC (ADS1115 / MCP3008), so the analog soil-moisture sensor cannot be read
by the Raspberry Pi.  The assignment explicitly allows simulated sensor data if
that is declared in the report.  This script models what the planned setup
would have produced: a potted plant that is not watered for ten days, with a
slow soil-moisture drying curve, a daily temperature cycle and measurement
noise.
"""
import json

import numpy as np
import pandas as pd

from config import (
    DAYS,
    INTERVAL_MIN,
    RAW_CSV,
    RAW_META,
    SAMPLE_COUNT,
    SEED,
    START_TIMESTAMP,
)


def _ar1_noise(rng, n, white_sigma, phi):
    """Small correlated measurement noise (tests the denoising step)."""
    eps = rng.normal(0.0, white_sigma, n)
    out = np.empty(n)
    out[0] = eps[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def generate_dataset(seed=SEED):
    rng = np.random.default_rng(seed)
    n = SAMPLE_COUNT
    timestamps = pd.date_range(START_TIMESTAMP, periods=n, freq=f"{INTERVAL_MIN}min")
    hours_since_start = np.arange(n) * INTERVAL_MIN / 60.0
    days_since_start = hours_since_start / 24.0
    hour_of_day = timestamps.hour.to_numpy(dtype=float) + timestamps.minute.to_numpy(dtype=float) / 60.0

    # --- soil moisture (%, drying from about 65 % to about 16 %) -------------
    base = 8.0 + 57.0 * np.exp(-0.38 * days_since_start)
    diurnal = 0.6 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)
    soil = base + diurnal + _ar1_noise(rng, n, 0.20, 0.60)

    # Abrupt spikes make the raw trace look like a real, occasionally noisy
    # sensor trace; the median filter in preprocess.py should remove them.
    soil_outlier_idx = rng.choice(n, size=5, replace=False)
    soil[soil_outlier_idx] += rng.choice([-1.0, 1.0], size=5) * rng.uniform(6.0, 10.0, size=5)
    soil = np.clip(soil, 0.0, 100.0)

    # --- temperature (degC) --------------------------------------------------
    temp = (
        22.0
        + 4.0 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)
        + 0.5 * np.sin(2.0 * np.pi * days_since_start / DAYS - 0.8)
        + _ar1_noise(rng, n, 0.30, 0.50)
    )
    temp_outlier_idx = rng.choice(n, size=4, replace=False)
    temp[temp_outlier_idx] += rng.choice([-1.0, 1.0], size=4) * rng.uniform(2.5, 4.0, size=4)
    temp = np.clip(temp, 10.0, 35.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "soil_moisture_pct": np.round(soil, 2),
            "temperature_c": np.round(temp, 2),
        }
    )
    return df


def main():
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(RAW_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")

    meta = {
        "data_source": "synthetic",
        "note": (
            "Simulated sensor data. No real ADC/sensor readings were used because "
            "the project currently has no ADC (ADS1115 / MCP3008) for the analog "
            "soil-moisture sensor. The assignment permits simulated data if declared."
        ),
        "seed": SEED,
        "start_timestamp": START_TIMESTAMP,
        "days": DAYS,
        "interval_minutes": INTERVAL_MIN,
        "n_samples": int(len(df)),
        "soil_moisture_pct": {
            "model": "8 + 57 * exp(-0.38 * day) + 0.6 * diurnal + AR(1) noise + outliers",
            "initial": float(df["soil_moisture_pct"].iloc[0]),
            "final": float(df["soil_moisture_pct"].iloc[-1]),
            "outlier_count": 5,
        },
        "temperature_c": {
            "model": "22 + 4 * diurnal + 0.5 * slow trend + AR(1) noise + outliers",
            "outlier_count": 4,
        },
        "columns": {
            "timestamp": "sample time (local time, 30-minute interval)",
            "soil_moisture_pct": "soil moisture in percent (simulated)",
            "temperature_c": "ambient temperature in degrees Celsius (simulated)",
        },
    }
    RAW_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote {len(df)} rows to {RAW_CSV}")
    print(df.head(3).to_string(index=False))
    print("...")
    print(df.tail(3).to_string(index=False))
    print(
        f"soil moisture: {df['soil_moisture_pct'].min():.2f} .. "
        f"{df['soil_moisture_pct'].max():.2f} %"
    )
    print(
        f"temperature:   {df['temperature_c'].min():.2f} .. "
        f"{df['temperature_c'].max():.2f} degC"
    )


if __name__ == "__main__":
    main()
