import pandas as pd
from helpers import configurations, inputs, scores, splits, winners

data = pd.read_csv("data/processed/daily_features.csv")
train, validation = splits(data)
rows = []
for config_id, (config, model) in enumerate(configurations()):
    model.fit(inputs(train, config["features"]), train.ride_count)
    predicted = model.predict(inputs(validation, config["features"]))
    rows.append({"config_id": config_id, **config, **scores(validation.ride_count, predicted)})
results = pd.DataFrame(rows)
results.to_csv("modeling/results/experiments_results.csv", index=False)
winners(results).to_csv("modeling/results/validation_comparison.csv", index=False)
