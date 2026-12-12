# Predicting Bluebikes Ridership Using Weather and Temporal Features

Presentation Youtube link: https://youtu.be/D7r-KOSUX9c

## Build and run

Requires Python 3.13, pip, and GNU Make. Tested on Windows; GitHub Actions tests on Ubuntu.

From the repository root run:
```sh
make all
```

This installs dependencies, runs tests, and regenerates results and plots using the included processed data. 

Run `make test` for tests, run `make full` to download and process raw data and regenerate results.

## Organization

- `data/`: collection, cleaning, and processed CSV.
- `modeling/`: features, baseline, experiments, evaluation, and results.
- `visualization/`: visualization scripts and images.
- `tests/test_pipeline.py`: tests trip cleaning, chronological splits, and selection using the three metrics.

## Goal

The goal of this project is to predict the total number of Bluebikes rides on a given day using weather conditions and calendar features, and evaluate prediction performance on later dates using observed weather data.

## Data

- **Bluebike Ridership:** `data/collect_data.py` downloads 48 monthly archives from the [Bluebikes public archive](https://s3.amazonaws.com/hubway-data/index.html), serving as the prediction target.
- **Weather:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), ERA5 at coordinates 42.3601, -71.0589 (Boston's coordinates). Daily summaries are downloaded as CSV.

## DataCleaning

`data/data_processing.py`:

- Standardizes timestamp names and parses start and stop times.
- Removes duplicates in monthly CSV based on duplicated ride IDs or completely duplicated rows.
- Removes unparseable timestamps and invalid (zero or negative) durations.
- Counts rides by start date.
- Omits weather metadata, standardizes column names, joins by date, and drops incomplete rows.

**Output:** The processed dataset contains 1,460 daily records, dates without trip records are omitted rather than treated as zero rides, and duplicates are removed.

## Features and models

| Set | Features |
|---|---|
| Basic | Mean temperature (°C), precipitation (mm), snowfall (cm), maximum wind (km/h), month, weekday |
| Expanded | Basic set with the addition of temperature squared and years since 2022 |

- Weather directly affects riding conditions, while month and weekday capture seasonal and weekly patterns as well as special time windows such as school years.
- Expanded features attempts to capture temperature curvature and usage trend throughout the years.
- Month and weekday are encoded as categorical features.
- Min/max temperature and rainfall are excluded to limit overlapping predictors.

The two feature sets are then tested with the following models:

| Model | Purpose and settings |
|---|---|
| Linear Regression | Simple additive reference, easy to interpret |
| Random Forest | Captures nonlinear relationships; 100 trees, depths 5/10/15/unlimited, minimum leaf sizes 1/3/5 |
| XGBoost | Boosted nonlinear trees, works well with tabular data; 200 rounds, learning rate 0.05, depths 2/3 |

The mean baseline predicts training-average rides. The parameter grid tests different model complexities.

## Training and evaluation

- Train 30 configurations on 2022-2023 and validate on 2024.
- Select each model separately by lowest MAE, lowest RMSE, and highest R².
- MAE measures average error; RMSE highlights large misses; R² measures improvement over always predicting the evaluation set mean.
- Refit selected configurations on 2022-2024 and evaluate on 2025.

[Validation selections](modeling/results/validation_comparison.csv): XGBoost MAE 2,980; Random Forest 3,046; Linear Regression 3,150. All three criteria selected the same configuration for each model, with basic features consistently outperforming the expanded set.

## Results and visualizations

[2025 results](modeling/results/test_results.csv) & [daily predictions](modeling/results/predictions.csv).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 5,194 | 5,912 | -0.069 |
| Linear Regression | 2,354 | 2,741 | 0.770 |
| Random Forest | 2,247 | 2,699 | 0.777 |
| XGBoost | 2,202 | 2,601 | 0.793 |

XGBoost has the lowest validation and follow-up MAE, reducing 2025 MAE by about 58% compared to the baseline.

![Temperature versus rides](visualization/temperature_ridership.png)

- A scatter plot shows the relationship between temperature and rides. Warmer days tend to have more rides.

![2025 predictions](visualization/evaluation.png)

- A line plot compares actual and predicted rides over time. Models track seasonality but tend to underpredict, especially during busy times.

![Actual versus predicted ridership](visualization/actual_vs_predicted_ridership.png)

- A scatter plot shows agreement with actual ride counts. Points below the perfect prediction diagonal means underprediction, and above means overprediction.

![Model comparison](visualization/model_comparison.png)

- Bar charts allows easy comparison when it comes to model scores. MAE-selected models outperform the baseline across all three metrics.

![Monthly errors](visualization/monthly_errors.png)

- Line plots demonstrate how errors change by month. [Monthly errors](modeling/results/error.csv) show MAE and bias (predicted minus actual), where negative bias means underprediction.
- Random Forest has the largest monthly MAE of 3,779 rides/day in November.

## Limitations

- Uses observed weather, where forecast errors are not evaluated.
- One weather grid represents the entire service area.
- Uses EST weather dates, which differ from Boston daylight time by 1 hour.
- Omits holidays, events, station availability, and system size.
- Uses only one validation year and a limited parameter grid.
- Previously inspected 2025 data is not an untouched test set.

## Contributing

Open an issue or pull request describing your change, and run `make test` before submitting.
