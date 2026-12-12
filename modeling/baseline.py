import pandas as pd
from sklearn.linear_model import LinearRegression
from helpers import inputs, scores, splits

data = pd.read_csv("data/processed/daily_features.csv")
train, validation = splits(data)
model = LinearRegression().fit(inputs(train, "basic"), train.ride_count)
predictions = {
    "Mean baseline": [train.ride_count.mean()] * len(validation),
    "Linear Regression": model.predict(inputs(validation, "basic")),
}
rows = [{"model": name, **scores(validation.ride_count, predicted)} for name, predicted in predictions.items()]
pd.DataFrame(rows).to_csv("modeling/results/baseline_results.csv", index=False)
