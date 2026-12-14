# ProjectSem3_2025

Repository: https://github.com/zhoujunou2/ProjectSem3_2025

A Raspberry Pi soil-moisture / temperature project for the Project Semester 3
assignment. The repository contains the Part 1 Agile planning artefacts, the
Part 2 digital bench validation of the soil-moisture sensor, and a reproducible
**synthetic-data prototype** of the Part 3 data-analysis pipeline:

1. Generate a two-day, 30-minute-resolution synthetic sensor dataset (soil
   moisture and temperature) because the kit has no ADC for the analog soil
   moisture sensor.
2. Denoise the series with a centred rolling median filter, normalise both
   variables to `[0, 1]`, compute descriptive statistics and draw time-series
   plots.
3. Fit a simple linear-regression baseline and a lightweight LSTM, both
   forecasting soil moisture and temperature 12 hours (24 samples) ahead from
   the previous 12 hours (24 samples) of data.
4. Evaluate both models on the final 20 % hold-out period (20 points,
   2026-12-14 14:00–23:30), with RMSE, MAE and R², and save prediction figures
   and a metrics table.

> **Simulation disclosure.** The Part 3 forecasting dataset is synthetic: no
> continuous physical soil-moisture or temperature series were collected. The
> assignment permits simulated sensor data if this is declared in the report;
> the rationale is recorded in `data/raw/simulated_sensor_data_meta.json` and
> should also be stated in the report. A separate Part 2 bench test did record
> real **digital** (HIGH/LOW) soil-moisture readings; see "Part 2 hardware
> validation" below.

> **Current scope.** This repository is the Part 1 Agile package, the Part 2
> hardware bench-validation evidence, and the Part 3 analysis-pipeline
> prototype. The Raspberry Pi reads the sensor module's digital output (DO)
> on GPIO17; there is no ADC (ADS1115 / MCP3008), so the analog output (AO)
> and continuous soil-moisture percentages are not available. The humidity
> variable is soil moisture only; no air-humidity data are used.

## Repository layout

```
ProjectSem3_2025/
├── data/
│   ├── hardware/
│   │   ├── soil_sensor_digital_test_2026-12-14.csv
│   │   └── soil_sensor_digital_test_2026-12-14_meta.json
│   ├── raw/
│   │   ├── simulated_sensor_data.csv
│   │   └── simulated_sensor_data_meta.json
│   └── processed/
│       ├── preprocessed_data.csv
│       ├── scaler_params.json
│       ├── descriptive_statistics.csv
│       ├── model_metrics.csv
│       └── test_predictions.csv
├── docs/
│   ├── Agile_Process.docx
│   ├── Part2_Hardware_Validation.docx
│   ├── Sprint_Burndown.xlsx
│   └── figures/
│       ├── agile_burndown.png
│       ├── hardware_setup.jpg
│       ├── hardware_wiring_closeup.jpg
│       ├── hardware_wiring_diagram.png
│       ├── soil_sensor_digital_test.png
│       └── terminal_evidence.png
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
│   ├── test_soil_sensor.py
│   └── run_all.py
├── requirements.txt
└── README.md
```

## Data description

- Period: two days, 2026-12-13 00:00 to 2026-12-14 23:30 (local time).
- Sampling interval: 30 minutes, 96 rows.
- Columns:
  - `timestamp` – sample time.
  - `soil_moisture_pct` – soil moisture in percent (the plant "humidity"
    reading; simulated).
  - `temperature_c` – ambient temperature in °C (simulated).
- The simulated soil starts at about 65 % and dries toward about 34 % over the
  two days without watering. Five spike outliers and four temperature outliers
  are injected so that the denoising step is meaningful.
- A random seed (`42`) makes the dataset exactly reproducible.
- The descriptive statistics after denoising are in
  `data/processed/descriptive_statistics.csv`:

  | variable | mean | std | min | max | median |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | soil_moisture_pct_clean | 48.089 | 8.674 | 34.43 | 63.90 | 46.95 |
  | temperature_c_clean | 22.006 | 2.890 | 17.59 | 27.08 | 22.015 |

- The "humidity" target in this prototype is soil moisture, matching the
  soil-moisture sensor in Part 2. No air-humidity column is used.

## Preprocessing

- **Denoising:** centred rolling median, window = 5 samples (2.5 hours). It
  removes isolated spikes while preserving the drying trend.
- **Normalisation:** min-max scaling of each cleaned series to `[0, 1]`.
- **Time split:** the first 80 % of rows (76 rows) are training data; the last
  20 % (20 rows, the hold-out period 2026-12-14 14:00–23:30) are the test
  period. The scaling is applied to the complete series as required for the
  `[0, 1]` deliverable.
- Plots: `figures/denoising_comparison.png` and `figures/normalized_data.png`.

## Forecasting models

- **Target:** soil moisture (%) and temperature (°C) 12 hours ahead.
- **Input:** the previous 12 hours (24 samples) of both normalised variables,
  with time-of-day sin/cos features.
- **Split:** 49 forecast origins in total; 29 are used for training (their
  targets stay inside the first 76 rows), of which the last 5 training origins
  are held out for validation; the remaining 20 origins are the test set
  (targets cover 2026-12-14 14:00–23:30).
- **Linear baseline:** `sklearn.linear_model.LinearRegression` with origin
  moisture/temperature, origin and target time-of-day harmonics. Multi-output.
- **LSTM:** PyTorch, 1 layer, hidden size 32, dropout 0.1, input features
  (moisture, temperature, sin-hour, cos-hour). The final hidden state is
  concatenated with the last observed moisture/temperature and the target-time
  sin/cos before the output head; the output is added to the last observation
  (residual/persistence skip). AdamW, MSE, early stopping (max 400 epochs,
  patience 50). The best validation state is restored before testing.
- Test metrics: `data/processed/model_metrics.csv`; predictions:
  `data/processed/test_predictions.csv`; figures:
  `figures/test_predictions.png` and `figures/lstm_training_loss.png`.

## Part 3 current results (20-point simulated hold-out)

| model | target | RMSE | MAE | R² |
| --- | --- | ---: | ---: | ---: |
| Linear regression | soil moisture (%) | 1.2152 | 1.1132 | 0.4643 |
| Linear regression | temperature (°C) | 0.3829 | 0.3181 | 0.9651 |
| LSTM | soil moisture (%) | 0.7971 | 0.6966 | 0.7695 |
| LSTM | temperature (°C) | 1.5339 | 1.3647 | 0.4396 |

With only two days of data and 12-hour input windows, the LSTM achieved a
lower soil-moisture error than the linear baseline on this hold-out, but the
linear baseline was much stronger for temperature. These results are
preliminary: there are only 20 test origins, and a longer real-world dataset
would be needed before drawing a firm conclusion about either model.

## Part 1 Agile artefacts

- `docs/Agile_Process.docx` – Part 1: The Agile Process, including the epic,
  seven user stories with acceptance criteria, story points, priorities, the
  23-task sprint backlog, burndown figure, review/retrospective, Definition of
  Done and risks.
- `docs/Sprint_Burndown.xlsx` – the live workbook with `Summary`,
  `Product_Backlog`, `Sprint_Backlog`, `Daily_Log` and `Burndown` sheets. The
  workbook uses formulas and a line chart for planned versus actual remaining
  effort.
- `docs/figures/agile_burndown.png` – the report-ready burndown figure.

The plan uses **one two-week sprint, 14–27 December 2026**, with 30 estimated
hours of capacity. As of 14 December 2026: 16.0 estimated hours are Done,
14.0 hours remain, 15 of 23 tasks are Done, and 2.5 hours of actual stopwatch
effort have been recorded. The Agile plan is a planning snapshot; the final
report will include the real commit history.

## Part 2 hardware validation (digital output)

The Part 2 bench test verified that the soil-moisture module's digital output
(DO) reaches the Raspberry Pi. It is a functional HIGH/LOW test, not a
calibrated moisture measurement.

- **Hardware:** Raspberry Pi 4 Model B (Raspberry Pi OS Bookworm, Python 3.11.2)
  and an FC-28-style soil-moisture module with an on-board comparator. The
  module's AO output is **not connected** because no ADS1115/MCP3008 ADC is
  available.
- **Wiring:** module VCC to Pi 3.3 V, GND to GND, DO to GPIO17 (physical header
  pin 11); AO left unconnected. The logical wiring is shown in
  `docs/figures/hardware_wiring_diagram.png`; the bench setup photograph is
  `docs/figures/hardware_setup.jpg`; the sensor-side close-up is
  `docs/figures/hardware_wiring_closeup.jpg` (Chinese silkscreen masked).
- **Program:** `src/test_soil_sensor.py` configures GPIO17 as an input with a
  pull-down resistor, samples every 0.1 s, writes CSV rows, and prints every DO
  transition in `--watch` mode. A guided dry/wet/dry mode is also available.
- **Test runs (2026-12-14, local time):**
  - Dry control (start 21:55:10, 600 s): 5,989 samples, 5,989 HIGH, 0 LOW,
    0 transitions.
  - Immersion test (start 22:09:02, about 283 s): 2,824 samples, 2,041 HIGH,
    783 LOW, 53 transitions. The clean interval was HIGH for 21.741 s, LOW for
    2.905 s (22:11:22.7-22:11:25.7), then HIGH for 139.376 s to the end of the
    recording. The LOW interval is consistent with the probe being briefly
    immersed; the output returned to HIGH after removal.
- **Result:** qualified pass for the digital path. The rapid transitions before
  the clean interval indicate some threshold or contact sensitivity, and the
  comparator threshold was not calibrated. The full write-up is
  `docs/Part2_Hardware_Validation.docx`; the archived log and metadata are in
  `data/hardware/`, the trace is `docs/figures/soil_sensor_digital_test.png`, and
  the terminal run summary is `docs/figures/terminal_evidence.png`.
- **Timing note:** the timestamps in the archived second-run CSV were
  reconstructed from the monotonic elapsed time because the original logger
  wrote one constant timestamp per row. The deployed program now stamps each
  sample; this correction does not affect the durations above.
- **Not a Part 3 dataset:** the DO test gives only 0/1 state and cannot provide
  the continuous soil-moisture series required for the Part 3 preprocessing,
  regression and LSTM experiments. Part 3 therefore continues to use the
  synthetic two-day dataset described above.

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

- The Part 2 DO bench test is complete; acquire an ADS1115/MCP3008 ADC to read
  the AO output, calibrate continuous moisture values, and add repeat trials if
  the kit becomes available.
- Use `docs/Part2_Hardware_Validation.docx` and the `data/hardware/` evidence in
  the final report's hardware section.
- Keep the workbook current: update task status, completion dates, actual
  hours and the as-of date as work continues.
- Write the final report chapters (introduction, hardware, software, results
  and discussion), appendices A/B, cover page and table of contents.
- Produce the <10-minute Bilibili demo video and final PDF, checking that no
  Chinese text appears in the report or figure labels.
