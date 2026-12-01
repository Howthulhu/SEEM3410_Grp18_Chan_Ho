import simpy
import numpy as np
import pandas as pd
import json
import os
import math

OUTPUT_DIR = "outputs"

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
OPEN_MIN = 6 * 60            # 06:00 in minutes after midnight
CLOSE_MIN = 22 * 60          # 22:00
DAY_LENGTH = CLOSE_MIN - OPEN_MIN      # 960 minutes
WARMUP_MIN = 60                         # first 60 minutes discarded
MEASURE_LENGTH = DAY_LENGTH - WARMUP_MIN  # 900 minutes (15 hours)
REPLICATIONS = 30

# Customer-choice parameters (seconds)
TAU = 30                  # behavioural noise in the logit choice
PREF_MEAN = 0
PREF_SD = 20              # delta: extra perceived time cost of staffed checkout
                          # (positive = prefers self-service)

# Cost parameters (PLN per hour)
STAFFED_COST = 45
KIOSK_COST = 3.28
ATTENDANT_COST = 45
ATTENDANT_RATIO = 5
OPERATING_HOURS = 16

# Two-sided 95% t critical values, df = 1..30
T_CRIT = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
          2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101,
          2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052,
          2.048, 2.045, 2.042]

# ------------------------------------------------------------
# Load inputs created by 01_clean_data.py
# ------------------------------------------------------------
arrival_profile = pd.read_csv(os.path.join(OUTPUT_DIR, "arrival_profile.csv"))
basket_distribution = pd.read_csv(os.path.join(OUTPUT_DIR, "basket_distribution.csv"))

with open(os.path.join(OUTPUT_DIR, "service_parameters.json")) as f:
    service_parameters = json.load(f)

residuals = {
    "staffed": np.load(os.path.join(OUTPUT_DIR, "staffed_residuals.npy")),
    "self_checkout": np.load(os.path.join(OUTPUT_DIR, "self_checkout_residuals.npy")),
}

# Keep only arrival slots inside trading hours (06:00 <= start < 22:00)
arrival_profile = arrival_profile.copy()
arrival_profile["start_min"] = arrival_profile["hour"] * 60 + arrival_profile["minute"]
arrival_profile = arrival_profile[
    (arrival_profile["start_min"] >= OPEN_MIN)
    & (arrival_profile["start_min"] < CLOSE_MIN)
].reset_index(drop=True)

SLOT_STARTS = arrival_profile["start_min"].to_numpy()
SLOT_RATES = arrival_profile["arrival_rate_per_minute"].to_numpy()
SLOT_PROBS = SLOT_RATES / SLOT_RATES.sum()
MEAN_DAILY_ARRIVALS = SLOT_RATES.sum() * 15

BASKET_SIZES = basket_distribution["basket_size"].to_numpy()
BASKET_PROBS = basket_distribution["probability"].to_numpy()
AVG_BASKET = float((BASKET_SIZES * BASKET_PROBS).sum())


def fitted_service_time(channel, basket_size):
    """Mean service time in seconds."""
    p = service_parameters[channel]
    return p["intercept"] + p["slope"] * basket_size


AVG_SERVICE = {
    "staffed": fitted_service_time("staffed", AVG_BASKET),
    "self_checkout": fitted_service_time("self_checkout", AVG_BASKET),
}


# ------------------------------------------------------------
# Customer stream (identical for every policy: common random numbers)
# ------------------------------------------------------------
def generate_customers(seed, arrival_mult = 1.0):
    """Pre-draw every random input of a simulated day from one seed."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(MEAN_DAILY_ARRIVALS*arrival_mult)

    slot_index = rng.choice(len(SLOT_STARTS), size=n, p=SLOT_PROBS)
    arrival = SLOT_STARTS[slot_index] - OPEN_MIN + rng.uniform(0, 15, size=n)
    arrival = np.minimum(arrival, DAY_LENGTH - 1e-6)

    return pd.DataFrame({
        "arrival": arrival,                                    # minutes after 06:00
        "basket": rng.choice(BASKET_SIZES, size=n, p=BASKET_PROBS),
        "preference": rng.normal(PREF_MEAN, PREF_SD, size=n),
        "u_choice": rng.random(n),
        "resid_staffed": rng.choice(residuals["staffed"], size=n),
        "resid_self": rng.choice(residuals["self_checkout"], size=n),
    }).sort_values("arrival").reset_index(drop=True)


# ------------------------------------------------------------
# One replication of one policy
# ------------------------------------------------------------
def run_replication(customers, c1, c8, sco_service_mult=1.0):
    """Simulate one day for capacities (c1 staffed, c8 self-checkout)."""
    if c1 <= 0 and c8 <= 0:
        raise ValueError("At least one counter or kiosk is required")

    cap = {"staffed": c1, "self_checkout": c8}
    env = simpy.Environment()
    res = {k: (simpy.Resource(env, capacity=v) if v > 0 else None)
           for k, v in cap.items()}

    queue_len = {"staffed": 0, "self_checkout": 0}   # customers waiting
    busy = {"staffed": 0, "self_checkout": 0}        # servers in use
    q_integral = {"staffed": 0.0, "self_checkout": 0.0}
    b_integral = {"staffed": 0.0, "self_checkout": 0.0}
    last = [0.0]
    records = []

    def tally():
        """Accumulate time-weighted state over the measurement window.
        Call BEFORE every change of queue_len or busy."""
        lo = max(last[0], WARMUP_MIN)
        hi = min(env.now, DAY_LENGTH)
        if hi > lo:
            for k in cap:
                q_integral[k] += queue_len[k] * (hi - lo)
                b_integral[k] += busy[k] * (hi - lo)
        last[0] = env.now

    def expected_wait(k):
        """Estimated wait in seconds: queue length x mean service / servers."""
        return queue_len[k] * AVG_SERVICE[k] / cap[k]

    def choose(b, delta, u):
        if cap["self_checkout"] == 0:
            return "staffed"
        if cap["staffed"] == 0:
            return "self_checkout"
        t_staffed = expected_wait("staffed") + fitted_service_time("staffed", b)
        t_self = (expected_wait("self_checkout") + fitted_service_time("self_checkout", b))* sco_service_mult
        x = (t_staffed - t_self + delta) / TAU
        p_staffed = 1.0 / (1.0 + np.exp(np.clip(x, -50, 50)))
        return "staffed" if u < p_staffed else "self_checkout"

    def customer(row):
        yield env.timeout(row.arrival)
        arrival_time = env.now
        k = choose(row.basket, row.preference, row.u_choice)

        tally()
        queue_len[k] += 1
        request = res[k].request()
        yield request                       # waits here if all servers busy

        tally()
        queue_len[k] -= 1
        busy[k] += 1
        wait_sec = (env.now - arrival_time) * 60

        resid = row.resid_staffed if k == "staffed" else row.resid_self
        base_sec = fitted_service_time(k, row.basket) + resid
        if k == "self_checkout":
            service_sec = max(base_sec * sco_service_mult, 1.0)
        else:
            service_sec = max(base_sec, 1.0)
        yield env.timeout(service_sec / 60)

        tally()
        busy[k] -= 1
        res[k].release(request)

        if arrival_time >= WARMUP_MIN:      # warm-up customers are not recorded
            records.append((k, row.basket, wait_sec, service_sec))

    for row in customers.itertuples(index=False):
        env.process(customer(row))

    env.run()                               # runs until every customer has departed
    drain_minutes = max(0.0, env.now - DAY_LENGTH)

    df = pd.DataFrame(records, columns=["channel", "basket", "wait", "service"])
    out = {
        "customers_measured": len(df),
        "avg_wait": df["wait"].mean(),
        "p90_wait": df["wait"].quantile(0.90),
        "pct_wait_over_120s": (df["wait"] > 120).mean() * 100,
        "staffed_share": (df["channel"] == "staffed").mean() * 100,
        "self_share": (df["channel"] == "self_checkout").mean() * 100,
        "drain_minutes": drain_minutes,
        "unstable": drain_minutes > 180,
    }
    for k, short in [("staffed", "staffed"), ("self_checkout", "self")]:
        out[f"avg_queue_{short}"] = q_integral[k] / MEASURE_LENGTH
        out[f"util_{short}"] = (
            b_integral[k] / (MEASURE_LENGTH * cap[k]) if cap[k] > 0 else np.nan
        )
    return out


# ------------------------------------------------------------
# Cost, statistics, experiments
# ------------------------------------------------------------
def daily_cost(c1, c8):
    attendants = math.ceil(c8 / ATTENDANT_RATIO)
    hourly = STAFFED_COST * c1 + KIOSK_COST * c8 + ATTENDANT_COST * attendants
    return hourly * OPERATING_HOURS


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    m = values.mean()
    if n < 2:
        return m, np.nan
    t = T_CRIT[n - 2] if n - 1 <= len(T_CRIT) else 1.96
    return m, t * values.std(ddof=1) / math.sqrt(n)


METRICS = ["avg_wait", "p90_wait", "pct_wait_over_120s", "avg_queue_staffed",
           "avg_queue_self", "util_staffed", "util_self", "staffed_share",
           "self_share", "drain_minutes"]
PAIRED = ["avg_wait", "p90_wait", "pct_wait_over_120s"]


def run_experiments(scenarios, baseline_name, daily_budget,
                    arrival_mult=1.0, sco_service_mult=1.0, tag="base"):
    # Common random numbers: one customer stream per seed, reused by all policies
    streams = [
        generate_customers(seed, arrival_mult=arrival_mult)
        for seed in range(REPLICATIONS)
    ]

    rep_rows = []
    for sc in scenarios:
        print(f"[{tag}] Running {sc['name']}: {sc['c1']} staffed, {sc['c8']} self-checkout")
        for seed, customers in enumerate(streams):
            r = run_replication(
                customers, sc["c1"], sc["c8"], sco_service_mult=sco_service_mult
            )
            r.update({
                "scenario": sc["name"],
                "seed": seed,
                "c1": sc["c1"],
                "c8": sc["c8"],
                "arrival_mult": arrival_mult,
                "sco_service_mult": sco_service_mult,
            })
            rep_rows.append(r)

    reps = pd.DataFrame(rep_rows)
    reps.to_csv(os.path.join(OUTPUT_DIR, f"replication_results_{tag}.csv"), index=False)

    summary_rows = []
    for sc in scenarios:
        d = reps[reps["scenario"] == sc["name"]]
        cost = daily_cost(sc["c1"], sc["c8"])
        row = {
            "tag": tag,
            "arrival_mult": arrival_mult,
            "sco_service_mult": sco_service_mult,
            "scenario": sc["name"],
            "staffed_capacity": sc["c1"],
            "self_capacity": sc["c8"],
            "staffed_to_sco_ratio": sc["c1"] / sc["c8"] if sc["c8"] > 0 else np.nan,
            "daily_cost": cost,
            "within_budget": cost <= daily_budget,
            "unstable_replications": int(d["unstable"].sum()),
        }
        for m in METRICS:
            mean, half = mean_ci(d[m])
            row[m] = mean
            row[m + "_ci"] = half
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUTPUT_DIR, f"scenario_summary_{tag}.csv"), index=False)

    base = reps[reps["scenario"] == baseline_name].sort_values("seed")
    paired_rows = []
    for sc in scenarios:
        d = reps[reps["scenario"] == sc["name"]].sort_values("seed")
        row = {
            "tag": tag,
            "arrival_mult": arrival_mult,
            "sco_service_mult": sco_service_mult,
            "scenario": sc["name"],
            "versus": baseline_name,
        }
        for m in PAIRED:
            diff = d[m].to_numpy() - base[m].to_numpy()
            mean, half = mean_ci(diff)
            row[m + "_diff"] = mean
            row[m + "_diff_ci"] = half
        paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(os.path.join(OUTPUT_DIR, f"paired_differences_{tag}.csv"), index=False)

    return summary, paired


if __name__ == "__main__":
    scenarios = [
        {"name": "S0_baseline_7_5", "c1": 7, "c8": 5},
        {"name": "S1_6_5", "c1": 6, "c8": 5},
        {"name": "S2_5_10", "c1": 5, "c8": 10},
        {"name": "S3_4_15", "c1": 4, "c8": 15},
        {"name": "S4_3_18", "c1": 3, "c8": 18},
        {"name": "S5_8_0", "c1": 8, "c8": 0},
    ]
    BASELINE = "S0_baseline_7_5"
    DAILY_BUDGET = daily_cost(7, 5)

    arr_mults = [0.8, 1.0, 1.2]
    sco_mults = [0.8, 1.0, 1.2]

    all_summaries = []
    all_paired = []

    for a in arr_mults:
        for s in sco_mults:
            tag = f"arr{str(a).replace('.', '')}_sco{str(s).replace('.', '')}"
            summary, paired = run_experiments(
                scenarios, BASELINE, DAILY_BUDGET,
                arrival_mult=a, sco_service_mult=s, tag=tag
            )
            all_summaries.append(summary)
            all_paired.append(paired)

    combined_summary = pd.concat(all_summaries, ignore_index=True)
    combined_paired = pd.concat(all_paired, ignore_index=True)

    combined_summary.to_csv(os.path.join(OUTPUT_DIR, "sensitivity_all_summary.csv"), index=False)
    combined_paired.to_csv(os.path.join(OUTPUT_DIR, "sensitivity_all_paired.csv"), index=False)

    key_cols = ["tag", "scenario", "within_budget", "unstable_replications",
                "avg_wait", "p90_wait", "pct_wait_over_120s", "util_staffed", "util_self"]
    print("\n=== Sensitivity Key Metrics (9 combinations x 6 scenarios) ===")
    print(combined_summary[key_cols].round(2).to_string(index=False))