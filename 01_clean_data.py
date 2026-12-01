
import pandas as pd
import numpy as np
import glob
import os
import json

DATA_DIR = "Input"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

transaction_files = glob.glob(os.path.join(DATA_DIR, "POS_transactions_*.csv"))
operator_files = glob.glob(os.path.join(DATA_DIR, "POS_operator_logs_*.csv"))

transactions = pd.concat(
    [pd.read_csv(f, parse_dates=["BeginDateTime", "EndDateTime"]) for f in transaction_files],
    ignore_index=True
)

operators = pd.concat(
    [pd.read_csv(f, parse_dates=["BeginDateTime"]) for f in operator_files],
    ignore_index=True
)

# Clean transaction data
transactions = transactions[
    (transactions["TranTime"] >= 0)
    & (transactions["TranTime"] < 1800)
    & (transactions["ArtNum"] > 0)
].copy()

transactions["channel"] = np.where(
    transactions["WorkstationGroupID"] == 1,
    "staffed",
    "self_checkout"
)

transactions["arrival_date"] = transactions["BeginDateTime"].dt.date
transactions["arrival_hour"] = transactions["BeginDateTime"].dt.hour
transactions["arrival_slot"] = transactions["BeginDateTime"].dt.floor("15min")
transactions["service_time"] = transactions["TranTime"]
transactions["basket_size"] = transactions["ArtNum"]

# Save cleaned transaction data
transactions.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_transactions.csv"),
    index=False
)

# Arrival rates by 15-minute slot
arrival_rates = (
    transactions
    .groupby("arrival_slot")
    .size()
    .reset_index(name="arrivals")
)

arrival_rates["arrival_rate_per_minute"] = arrival_rates["arrivals"] / 15
arrival_rates["hour"] = arrival_rates["arrival_slot"].dt.hour
arrival_rates["minute"] = arrival_rates["arrival_slot"].dt.minute

# Average arrival rate by time of day
arrival_profile = (
    arrival_rates
    .groupby(["hour", "minute"])
    ["arrival_rate_per_minute"]
    .mean()
    .reset_index()
)

arrival_profile.to_csv(
    os.path.join(OUTPUT_DIR, "arrival_profile.csv"),
    index=False
)

# Basket-size empirical distribution
basket_distribution = (
    transactions["basket_size"]
    .value_counts()
    .sort_index()
    .reset_index()
)
basket_distribution.columns = ["basket_size", "frequency"]
basket_distribution["probability"] = (
    basket_distribution["frequency"] / basket_distribution["frequency"].sum()
)

basket_distribution.to_csv(
    os.path.join(OUTPUT_DIR, "basket_distribution.csv"),
    index=False
)

# Fit linear service-time models
def fit_service_time(data, channel):
    d = data[data["channel"] == channel]
    x = d["basket_size"].to_numpy()
    y = d["service_time"].to_numpy()

    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    residuals = y - fitted

    return {
        "intercept": float(intercept),
        "slope": float(slope),
        "residuals": residuals.tolist(),
        "n": int(len(d))
    }

staffed_fit = fit_service_time(transactions, "staffed")
self_fit = fit_service_time(transactions, "self_checkout")

service_parameters = {
    "staffed": {
        "intercept": staffed_fit["intercept"],
        "slope": staffed_fit["slope"],
        "n": staffed_fit["n"]
    },
    "self_checkout": {
        "intercept": self_fit["intercept"],
        "slope": self_fit["slope"],
        "n": self_fit["n"]
    }
}

with open(os.path.join(OUTPUT_DIR, "service_parameters.json"), "w") as f:
    json.dump(service_parameters, f, indent=4)

np.save(
    os.path.join(OUTPUT_DIR, "staffed_residuals.npy"),
    np.array(staffed_fit["residuals"])
)

np.save(
    os.path.join(OUTPUT_DIR, "self_checkout_residuals.npy"),
    np.array(self_fit["residuals"])
)

# Observed channel shares by basket-size class
bins = [0, 3, 6, 10, 20, 50, np.inf]
labels = ["1-3", "4-6", "7-10", "11-20", "21-50", ">50"]
transactions["basket_class"] = pd.cut(
    transactions["basket_size"],
    bins=bins,
    labels=labels
)

channel_shares = (
    transactions
    .groupby(["basket_class", "channel"], observed=True)
    .size()
    .unstack(fill_value=0)
)

channel_shares["staffed_share"] = (
    channel_shares["staffed"] / channel_shares.sum(axis=1)
)
channel_shares["self_checkout_share"] = (
    channel_shares["self_checkout"] / channel_shares.sum(axis=1)
)

channel_shares.to_csv(
    os.path.join(OUTPUT_DIR, "observed_channel_shares.csv")
)

print("Data cleaning and input fitting completed.")
print(f"Cleaned transactions: {len(transactions)}")
print(f"Staffed service-time model: {staffed_fit['intercept']:.2f} + {staffed_fit['slope']:.2f} * basket_size")
print(f"Self-checkout service-time model: {self_fit['intercept']:.2f} + {self_fit['slope']:.2f} * basket_size")
