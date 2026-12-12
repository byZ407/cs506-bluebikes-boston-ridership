import pandas as pd
from helpers import configurations, inputs, scores

data = pd.read_csv("data/processed/daily_features.csv")
train = data[data.date < "2025-01-01"]
test = data[data.date >= "2025-01-01"]
selected = pd.read_csv("modeling/results/validation_comparison.csv")
configs = list(configurations())
predictions = test[["date", "ride_count"]].copy()
predictions["Mean baseline [reference]"] = train.ride_count.mean()
rows = [{"model": "Mean baseline", "features": "none", "config_id": -1,
         "selection_metric": "reference", "evaluation": "2025 follow-up",
         **scores(test.ride_count, predictions["Mean baseline [reference]"])}]
for row in selected.to_dict("records"):
    config, model = configs[row["config_id"]]
    model.fit(inputs(train, config["features"]), train.ride_count)
    predicted = model.predict(inputs(test, config["features"]))
    predictions[f"{row['model']} [{row['selection_metric']}]"] = predicted
    rows.append({"model": row["model"], "features": row["features"], "config_id": row["config_id"],
                 "selection_metric": row["selection_metric"], "evaluation": "2025 follow-up",
                 **scores(test.ride_count, predicted)})
pd.DataFrame(rows).to_csv("modeling/results/test_results.csv", index=False)
predictions.to_csv("modeling/results/predictions.csv", index=False)
