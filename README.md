# Pakistan Air Quality and Weather — Phase 01 + Phase 02

An end-to-end data and machine-learning project on hourly air-quality and weather data from 10 Pakistani cities.

- **Phase 01:** ETL pipeline and exploratory data analysis
- **Phase 02:** a scikit-learn pipeline that forecasts **PM2.5 24 hours ahead** for each city
- **Dashboard:** both phases in one Streamlit app

PyTorch and MLflow belong to the next phase.

**Cities:** Lahore, Karachi, Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, Quetta, Rahim Yar Khan, Sialkot

## Results at a glance
Ridge regression (`alpha=100`), from the saved run of 25 December 2026. Test period: 4 to 16 December 2026.

| Forecast | MAE (µg/m³) | RMSE | R² |
|---|---|---|---|
| **This model** | **24.16** | **35.97** | **0.49** |
| Persistence (same as now) | 25.43 | 39.95 | 0.37 |
| Training mean | 38.92 | 50.40 | -0.01 |

The model's MAE is **5% lower than persistence**, a modest gain. Accuracy varies widely by city (see [Model details](#model-details-phase-02)).

## Quick start
Requires Python 3.10 or newer.

```bash
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # Linux / macOS

pip install -r requirements.txt
python etl/etl_pipeline.py       # Phase 01: fetch, clean, load
python ml/train.py               # Phase 02: search, test, save
streamlit run streamlit_app.py
```

The saved model was trained with scikit-learn 1.10.0. Use `pip install -r requirements-lock.txt` to match it, or retrain.

## API key (optional)
Weather always comes from Open-Meteo (no key). Pollutants come from OpenWeather if you have a key, otherwise from Open-Meteo.

1. [Sign up at OpenWeather](https://home.openweathermap.org/users/sign_up) and copy a key from [My API keys](https://home.openweathermap.org/api_keys).
2. Copy `.env.example` to `.env` (`copy` on Windows, `cp` elsewhere).
3. Set `OPENWEATHER_API_KEY=your_key_here` with your real key.
4. Check it with `python etl/openweather_client.py`. A new key can take about 2 hours to activate (HTTP 401 until then).

Never commit `.env`, and never put a real key in `.env.example`.

| Setting | Values | Default |
|---|---|---|
| `OPENWEATHER_API_KEY` | your key, or empty | empty |
| `AIR_PROVIDER` | `auto`, `openweather`, `open-meteo` | `auto` |
| `PAST_DAYS` | 1 to 92 | 60 |

## Pipeline options
```bash
python etl/etl_pipeline.py --past-days 30
python etl/etl_pipeline.py --air-provider open-meteo
python etl/etl_pipeline.py --source saved                      # reuse data/raw/api_raw.csv, offline
python etl/etl_pipeline.py --source csv --input my_data.csv    # use your own CSV
```

A supplied CSV needs: `timestamp`, `city`, `latitude`, `longitude`, `pm10`, `pm2_5`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`, `temperature`, `humidity`, `precipitation`, `wind_speed`, `wind_direction`, `pressure`.

## ETL pipeline (Phase 01)
```mermaid
flowchart LR
    A[OpenWeather<br/>air pollution] --> E[Extract]
    B[Open-Meteo<br/>weather + fallback air] --> E
    E --> R[(api_raw.csv)]
    E --> T[Transform<br/>pandas]
    T --> V[Validate<br/>Pydantic]
    V -->|valid| L[Load]
    V -->|rejected| Q[(rejected_records.csv)]
    L --> C[(cleaned_dataset.csv)]
    L --> D[(air_quality.db)]
    L --> J[(etl_report.json)]
    C --> S[Streamlit dashboard + EDA]
```

**Extract.** HTTP 429, 5xx and network errors are retried (3 attempts). 401/403 stop the run at once so a bad key is not hidden. A city that fails is skipped with a warning. If no city can be downloaded, the saved raw copy is used.

**Transform.**
1. Drop optional pollutant columns that are entirely empty
2. Remove duplicate rows and duplicate (city, hour) pairs
3. Convert types and tidy city names
4. Fill gaps per city (interpolation up to 6 hours, then city median, then overall median)
5. Validate each row against physical limits (e.g. humidity 0–100, coordinates inside Pakistan)
6. Add calendar features, season, AQI and AQI category
7. Screen outliers (IQR and Z-score) and keep them, since pollution spikes are real events

**Load.** The CSV is overwritten and the SQLite table `air_quality` is replaced. The CSV is then read back to confirm there are no duplicate keys. The run report includes completeness, validity and uniqueness scores.

## ML pipeline (Phase 02)
**Task.** Regression: from what is known at hour *t*, predict PM2.5 at hour *t + 24* in the same city.

```mermaid
flowchart LR
    C[(cleaned_dataset.csv)] --> F[Lag features<br/>+ 24 h target]
    F --> S[Chronological split<br/>train / 24 h gap / test]
    S -->|train| G[GridSearchCV<br/>TimeSeriesSplit]
    G --> T[Test evaluation]
    S -->|test| T
    T --> M[(best_model.joblib<br/>reports)]
    M --> D[Dashboard forecast]
```

**Features (22 input columns).** Current pollutants and weather, PM2.5 lags (1, 3, 6, 12, 24 h), 24-hour rolling mean, hour, wind direction, weekend flag and city. `aqi` is excluded because it is computed from PM2.5.

**Preprocessing**, all inside the scikit-learn `Pipeline`:

| Columns | Steps |
|---|---|
| Numeric | median imputation, standard scaling |
| Hour, wind direction | sine/cosine encoding |
| City | most-frequent imputation, one-hot encoding |

**Search.** 16 candidates × 5 folds = 80 fits, using `TimeSeriesSplit` with a gap. The winner has the lowest MAE; RMSE and R² are also recorded.

| Model | Tuned | Best CV MAE |
|---|---|---|
| **Ridge** | `alpha` | **22.52** |
| Random forest | `n_estimators`, `max_depth`, `min_samples_leaf` | 24.70 |
| Histogram gradient boosting | `learning_rate`, `max_iter`, `max_depth` | 25.44 |

**No leakage.** The split is chronological (last 20% of the timeline is the test set), lags use only past values, preprocessing is fitted on training folds only, and the test set plays no part in choosing the model.

```bash
python ml/train.py                              # full grid
python ml/train.py --fast                       # small grid for demos
python ml/train.py --search random --n-iter 10
python ml/train.py --test-fraction 0.2 --cv-splits 5
```

Outputs: `models/best_model.joblib`, `reports/ml_report.json`, `reports/cv_results.csv`, `data/processed/test_predictions.csv`.

## Model details (Phase 02)
| City | Test MAE | R² |
|---|---|---|
| Rawalpindi | 11.75 | 0.52 |
| Islamabad | 11.80 | 0.51 |
| Karachi | 13.74 | -2.10 |
| Peshawar | 14.33 | 0.66 |
| Quetta | 17.39 | -1.15 |
| Rahim Yar Khan | 21.82 | 0.49 |
| Sialkot | 30.48 | 0.12 |
| Lahore | 32.16 | -0.01 |
| Multan | 32.62 | 0.34 |
| Faisalabad | 55.50 | 0.04 |

A negative R² means that, within that city's test period, the model did worse than predicting that period's own average.

**Most important inputs** (permutation importance): current PM2.5, city, PM10, 24-hour mean PM2.5 and PM2.5 24 hours ago.

**Error pattern.** On average the model predicts 5.9 µg/m³ too high, and 34% of forecasts fall within ±10 µg/m³.

## Dashboard
| Page | Contents |
|---|---|
| Overview | Key figures, AQI trends, category shares, latest reading per city |
| ETL pipeline | Run the pipeline, see each step, quality scores, outliers, and try the validator |
| EDA | Five questions, distributions, statistics, correlation matrix, custom queries |
| Air quality | Pollutants by city, AQI category mix, hourly, weekday and daily patterns |
| Weather | Weather trends and AQI against each weather variable |
| Cities | Ranking, city-by-hour heat map, weekly comparison |
| Data | Search, choose columns, download filtered CSV |
| ML pipeline | Data split, preprocessing, search space and folds, *Train now* button |
| Model results | Test scores, baselines, residuals, per-city errors, feature importance |
| Forecast | 24-hour forecast per city, with a what-if tool |
| About | Project summary, sources and limits |

Themes are Ocean, Forest, Sunset, Violet, Rose and Slate (sidebar, or `?theme=Forest` in the URL). Fonts load from Google Fonts, with fallbacks when offline.

## Data dictionary
| Group | Columns |
|---|---|
| Identifiers | `timestamp` (Pakistan time), `date`, `city`, `latitude`, `longitude` |
| Pollutants (µg/m³) | `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone` |
| Provider-specific | `nitrogen_monoxide`, `ammonia` (OpenWeather); `dust` (Open-Meteo) |
| Weather | `temperature` (°C), `humidity` (%), `precipitation` (mm), `wind_speed` (km/h), `wind_direction` (°), `pressure` (hPa) |
| AQI | `aqi`, `aqi_category` |
| Calendar | `year`, `month`, `month_name`, `day`, `week`, `day_of_week`, `hour`, `is_weekend`, `season` |

## Tests and demos
```bash
pip install -r requirements-dev.txt
python -m pytest -q tests          # 38 tests, no internet or key needed

python viva_demo.py                # Phase 01: validation, rerun, eda
python viva_demo_ml.py             # Phase 02: problem, preprocess, search, test, saved
```

Add a name to run one demo, e.g. `python viva_demo_ml.py search`. See [VIVA_PHASE2.md](VIVA_PHASE2.md) for the viva guide.

## Project structure
```
config.py          settings, paths, cities, ML constants
etl/               API clients, extract, validate, transform, load
eda/               analysis functions and key questions
ml/                features, pipeline, train, evaluate, predict
tests/             ETL, API and ML tests
data/              raw and processed data
models/            saved pipeline
reports/           ETL and ML reports
assets/            logo
streamlit_app.py   dashboard
viva_demo.py       Phase 01 demos
viva_demo_ml.py    Phase 02 demos
```

## Limitations
- Air-quality values are model estimates (CAMS-based), not ground-station readings.
- About two months of data cover one season, so the scores may not hold at other times of year.
- The test period is short, under two weeks.
- AQI is calculated from each hour's PM2.5 alone (US EPA breakpoints, 2024). The official EPA AQI uses a 24-hour average and other pollutants.

## Data sources and licence
Air quality: [OpenWeather](https://openweathermap.org/api/air-pollution) (ODbL) or [Open-Meteo](https://open-meteo.com) (CC BY 4.0). Weather: Open-Meteo (CC BY 4.0). Code: MIT, see [LICENSE](LICENSE).
