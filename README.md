# ProjectSem3_2025

Repository: https://github.com/zhoujunou2/ProjectSem3_2025

A Raspberry Pi soil-moisture / temperature project for the Project Semester 3
assignment. The repository currently contains a complete, reproducible
**synthetic-data prototype** of the data-analysis pipeline needed for Part 3 of
the report:

1. Generate a 10-day, 30-minute-resolution synthetic sensor dataset (soil
   moisture and temperature) because the kit has no ADC for the analog soil
   moisture sensor.
2. Denoise the series with a centred rolling median filter, normalise both
   variables to `[0, 1]`, compute descriptive statistics and draw time-series
   plots.
3. Fit a simple linear-regression baseline and a lightweight LSTM, both
   forecasting soil moisture and temperature 12 hours (24 samples) ahead from
   the previous 24 hours (48 samples) of data.
4. Evaluate both models on the final two days, with RMSE, MAE and R², and save
   prediction figures and a metrics table.

> **Simulation disclosure.** All measurements in this repository are synthetic.
> No physical sensor readings were collected. The assignment permits simulated
> sensor data if this is declared in the report. The limitation and rationale
> are recorded in `data/raw/simulated_sensor_data_meta.json` and should also be
> stated in the report.

> **Current scope.** This repository is the Part 3 analysis-pipeline prototype.
> It was executed on the PC because the Raspberry Pi currently has no ADC
> (ADS1115 / MCP3008) for the analog soil-moisture sensor, so Part 2 hardware is
> not yet operational. The pipeline is portable to the Pi and can be transferred
> there later.

## Repository layout

```
ProjectSem3_2025/
├── data/
│   ├── raw/
│   │   ├── simulated_sensor_data.csv
│   │   └── simulated_sensor_data_meta.json
│   └── processed/
│       ├── preprocessed_data.csv
│       ├── scaler_params.json
│       ├── descriptive_statistics.csv
│       ├── model_metrics.csv
│       └── test_predictions.csv
├── figures/
│   ├── denoising_comparison.png
│   ├── normalized_data.png
│   ├── test_predictions.png
│   └── lstm_training_loss.png
├── models/
│   ├── lstm_model.pt
│   └── lstm_training_history.csv
├── src/
│   ├── config.py
│   ├── simulate_data.py
│   ├── preprocess.py
│   ├── train_models.py
│   └── run_all.py
├── requirements.txt
└── README.md
```

## Data description

- Period: 10 days, 2026-12-04 00:00 to 2026-12-13 23:30 (local time).
- Sampling interval: 30 minutes, 480 rows.
- Columns:
  - `timestamp` – sample time.
  - `soil_moisture_pct` – soil moisture in percent (the plant "humidity"
    reading; simulated).
  - `temperature_c` – ambient temperature in °C (simulated).
- The simulated soil starts at about 65 % and dries toward about 9 % over the
  ten days without watering. Five spike outliers and four temperature outliers
  are injected so that the denoising step is meaningful.
- A random seed (`42`) makes the dataset exactly reproducible.
- The descriptive statistics after denoising are in
  `data/processed/descriptive_statistics.csv`:

  | variable | mean | std | min | max | median |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | soil_moisture_pct_clean | 22.710 | 14.612 | 8.98 | 63.90 | 15.80 |
  | temperature_c_clean | 21.959 | 2.862 | 17.26 | 26.50 | 22.11 |

- The "humidity" target in this prototype is soil moisture, matching the
  soil-moisture sensor in Part 2. If the report also needs air humidity, add a
  separate simulated `air_humidity_pct` column and state that clearly.

## Preprocessing

- **Denoising:** centred rolling median, window = 5 samples (2.5 hours). It
  removes isolated spikes while preserving the drying trend.
- **Normalisation:** min-max scaling of each cleaned series to `[0, 1]`.
- **Time split:** the first 80 % of rows (384 rows, 8 days) are training data;
  the last two days (96 rows) are the test period. The scaling is applied to
  the complete series as required for the `[0, 1]` deliverable.
- Plots: `figures/denoising_comparison.png` and `figures/normalized_data.png`.

## Forecasting models

- **Target:** soil moisture (%) and temperature (°C) 12 hours ahead.
- **Input:** the previous 24 hours (48 samples) of both normalised variables.
- **Split:** 409 forecast origins in total; 313 are used for training (their
  targets stay inside the first 384 rows), of which the last 24 training
  origins are held out for validation; the remaining 96 origins are the test
  set (targets cover the final two days, rows 384–479).
- **Linear baseline:** `sklearn.linear_model.LinearRegression` with origin
  moisture/temperature, origin and target time-of-day harmonics. Multi-output.
- **LSTM:** PyTorch, 1 layer, hidden size 32, dropout 0.1, input features
  (moisture, temperature, sin-hour, cos-hour). The final hidden state is
  concatenated with the last observed moisture/temperature and the target-time
  sin/cos before the output head. AdamW, MSE, early stopping (max 400 epochs,
  patience 50). The best validation state is restored before testing.
- Test metrics: `data/processed/model_metrics.csv`; predictions:
  `data/processed/test_predictions.csv`; figures:
  `figures/test_predictions.png` and `figures/lstm_training_loss.png`.

## Current results (last two days, simulated hold-out set)

| model | target | RMSE | MAE | R² |
| --- | --- | ---: | ---: | ---: |
| Linear regression | soil moisture (%) | 0.2712 | 0.2086 | 0.6998 |
| Linear regression | temperature (°C) | 0.4913 | 0.4003 | 0.9696 |
| LSTM | soil moisture (%) | 0.3654 | 0.2897 | 0.4552 |
| LSTM | temperature (°C) | 0.4503 | 0.3494 | 0.9744 |

The LSTM forecasts temperature slightly better than the linear baseline. For
soil moisture, the simple linear model is better on this synthetic series: the
trend is smooth and the long drying period makes extrapolation from the current
moisture level very effective. This is a useful result to discuss in the report
rather than a problem with the pipeline; a longer real-world dataset and further
tuning would be needed before concluding that the LSTM is superior.

## How to run

Use Python 3.11+ with the packages in `requirements.txt`. The project was
tested with Python 3.14.6, NumPy 2.5.4, Pandas 3.0.3, scikit-learn 1.9.0,
Matplotlib 3.11.0 and PyTorch 2.15.0+cpu.

```powershell
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python src/run_all.py
```

or run the stages separately:

```powershell
python src/simulate_data.py
python src/preprocess.py
python src/train_models.py
```

All paths are relative to the repository root and are created automatically.

## Next steps (not yet done)

- Confirm whether the report should use soil moisture as the "humidity" variable
  or add a simulated air-humidity column as well.
- Produce the Agile artefacts: Epic, user stories, tasks, story points, Sprint
  Backlog, and the Excel burndown chart.
- Keep real, incremental commits as the Agile artefacts, Part 2 hardware work
  and report are added to the _ProjectSem3_2025_ repository.
- Turn the synthetic prototype into the report's Part 2/Part 3 narrative,
  including the simulation disclosure, results, discussion and limitations, and
  produce the <10-minute demo video and final PDF report.
