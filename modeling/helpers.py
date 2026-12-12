import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from xgboost import XGBRegressor

FEATURES = {
    "basic": ["temp_mean", "precip_mm", "snow_cm", "wind_kmh", "month", "day_of_week"],
}
FEATURES["expanded"] = FEATURES["basic"] + ["temp_squared", "years_since_2022"]
METRICS = ["MAE", "RMSE", "R2"]


def inputs(data, feature_set):
    return pd.get_dummies(data[FEATURES[feature_set]], columns=["month", "day_of_week"], drop_first=True)


def scores(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted)
    }


def splits(data):
    return data[data.date < "2024-01-01"], data[(data.date >= "2024-01-01") & (data.date < "2025-01-01")]


def configurations():
    for features in FEATURES:
        yield {"model": "Linear Regression", "features": features}, LinearRegression()
        for depth in [5, 10, 15, None]:
            for leaf in [1, 3, 5]:
                parameters = {"n_estimators": 100, "max_depth": depth, "min_samples_leaf": leaf}
                yield {"model": "Random Forest", "features": features, **parameters}, RandomForestRegressor(**parameters, random_state=42)
        for depth in [2, 3]:
            parameters = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": depth}
            yield {"model": "XGBoost", "features": features, **parameters}, XGBRegressor(**parameters, random_state=42)


def winners(results):
    selected = []
    for metric in METRICS:
        rows = results.sort_values(metric, ascending=metric != "R2")
        selected.append(rows.groupby("model", sort=False).head(1).assign(selection_metric=metric))
    return pd.concat(selected, ignore_index=True)

