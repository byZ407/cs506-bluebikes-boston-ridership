import pandas as pd
import matplotlib.pyplot as plt


def save(name):
    plt.tight_layout()
    plt.savefig(f"visualization/{name}.png", dpi=200)
    plt.close()

models = ["Linear Regression", "Random Forest", "XGBoost"]
predictions = pd.read_csv("modeling/results/predictions.csv", parse_dates=["date"])
results = pd.read_csv("modeling/results/test_results.csv")

plt.figure(figsize=(11, 5))
plt.plot(predictions.date, predictions.ride_count, label="Actual", color="black", linewidth=1)
for model in models:
    plt.plot(predictions.date, predictions[model + " [MAE]"], label=model, linewidth=1, alpha=.7)
plt.title("Model Evaluation Using 2025 Daily Bluebikes Ridership")
plt.xlabel("Date")
plt.ylabel("Daily ride count")
plt.legend(loc="upper left")
save("evaluation")

plt.figure(figsize=(8, 6))
for model in models:
    plt.scatter(predictions.ride_count, predictions[model + " [MAE]"], label=model, s=15, alpha=.4)
values = predictions[["ride_count"] + [model + " [MAE]" for model in models]]
limits = [values.min().min(), values.max().max()]
plt.plot(limits, limits, "k--", label="Perfect prediction")
plt.title("Actual Ridership vs. Predicted Ridership")
plt.xlabel("Actual daily ride count")
plt.ylabel("Predicted daily ride count")
plt.legend(loc="upper left")
save("actual_vs_predicted_ridership")

comparison = results[results.selection_metric.isin(["MAE", "reference"])]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
    ax.bar(comparison.model, comparison[metric])
    ax.set_title(metric)
    ax.set_ylabel("Rides/day" if metric != "R2" else "R squared")
    ax.tick_params(axis="x", rotation=35)
fig.suptitle("2025 Follow-up: Models Selected by 2024 Validation MAE")
save("model_comparison")

errors = []
for model in models:
    frame = pd.DataFrame({"month": predictions.date.dt.month,
                          "error": predictions[model + " [MAE]"] - predictions.ride_count})
    summary = frame.groupby("month").agg(MAE=("error", lambda x: x.abs().mean()), bias=("error", "mean"))
    errors.append(summary.reset_index().assign(model=model))
monthly = pd.concat(errors)
monthly.to_csv("modeling/results/error.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ["MAE", "bias"]):
    monthly.pivot(index="month", columns="model", values=metric)[models].plot(ax=ax, marker="o")
axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
for ax, title in zip(axes, ["Average Absolute Error", "Bias: Predicted Minus Actual"]):
    ax.set(title=title, xlabel="Month", ylabel="Rides/day", xticks=range(1, 13))
    ax.legend(loc="upper left", fontsize=8)
fig.suptitle("2025 Follow-up Errors by Month")
save("monthly_errors")

