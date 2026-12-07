"""Train-only EDA + leakage screen. Reads cleaned_sample.parquet, uses split == 'train' ONLY.
Outputs: results/metrics/eda_*.csv, results/figures/eda_*.png"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; M = ROOT / "results/metrics"; F = ROOT / "results/figures"
d = pd.read_parquet(ROOT / "data/processed/cleaned_sample.parquet")
d = d[d.split == "train"].copy(); n = len(d); print("train rows", n)

d["pickup_hour"] = d.pickup_datetime.dt.hour; d["pickup_dow"] = d.pickup_datetime.dt.dayofweek
d["wait_request_to_pickup_s"] = (d.pickup_datetime - d.request_datetime).dt.total_seconds()
d["wait_onscene_to_pickup_s"] = (d.pickup_datetime - d.on_scene_datetime).dt.total_seconds()
d["ts_duration_s"] = (d.dropoff_datetime - d.pickup_datetime).dt.total_seconds()
d["trip_time_minus_ts_s"] = d.trip_time - d.ts_duration_s
d["pay_to_fare"] = d.driver_pay / d.base_passenger_fare
d["mph"] = d.trip_miles / (d.trip_time / 3600)

# 1 class balance + missing
pd.DataFrame({"n": [n], "n_pos": [d.y.sum()], "pos_rate": [d.y.mean()]}).to_csv(M / "eda_class_balance.csv", index=False)
(d.isna().mean().rename("missing_rate").to_frame().assign(n_missing=d.isna().sum())).to_csv(M / "eda_missing.csv")

# 2 numeric distributions
num = ["trip_miles", "trip_time", "base_passenger_fare", "driver_pay", "tolls", "bcf", "sales_tax", "congestion_surcharge",
       "airport_fee", "cbd_congestion_fee", "wait_request_to_pickup_s", "wait_onscene_to_pickup_s", "trip_time_minus_ts_s", "pay_to_fare", "mph"]
q = d[num].quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).T; q["mean"] = d[num].mean(); q["share_zero"] = (d[num] == 0).mean(); q["share_neg"] = (d[num] < 0).mean()
q.to_csv(M / "eda_numeric_summary.csv")

# 3 leakage screen: single-feature AUC (rank-based) on train; |AUC-0.5| large => inspect
def auc(x, y):
    m = x.notna(); x, y = x[m], y[m]; r = x.rank(method="average"); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rows = [(c, auc(d[c], d.y), d[c].corr(d.y)) for c in num + ["pickup_hour", "pickup_dow", "PULocationID", "DOLocationID"]]
pd.DataFrame(rows, columns=["feature", "single_feature_auc", "pearson_with_y"]).assign(abs_dev=lambda t: (t.single_feature_auc - .5).abs()).sort_values("abs_dev", ascending=False).to_csv(M / "eda_leakage_screen.csv", index=False)

# 4 group pos rates (with n)
def grp(col, name, minn=0):
    g = d.groupby(col).y.agg(n="size", pos_rate="mean").reset_index(); g = g[g.n >= minn]; g.to_csv(M / f"eda_posrate_by_{name}.csv", index=False); return g
g_h, g_w, g_c, g_m = grp("pickup_hour", "hour"), grp("pickup_dow", "dow"), grp("hvfhs_license_num", "company"), grp("month", "month")
g_pu = grp("PULocationID", "pickup_zone"); grp("DOLocationID", "dropoff_zone")
for f in ["shared_request_flag", "shared_match_flag", "access_a_ride_flag", "wav_request_flag", "wav_match_flag"]: grp(f, f)
d["miles_bin"] = pd.qcut(d.trip_miles, 10, duplicates="drop"); d["fare_bin"] = pd.qcut(d.base_passenger_fare, 10, duplicates="drop")
for b in ["miles_bin", "fare_bin"]: d.groupby(b, observed=True).y.agg(n="size", pos_rate="mean").reset_index().astype({b: str}).to_csv(M / f"eda_posrate_by_{b}.csv", index=False)
pd.DataFrame({"n_PU_zones": [d.PULocationID.nunique()], "n_DO_zones": [d.DOLocationID.nunique()],
              "PU_zones_lt30_rows": [(g_pu.n < 30).sum()], "PU_zone_264_265_rows": [d.PULocationID.isin([264, 265]).sum()],
              "DO_zone_264_265_rows": [d.DOLocationID.isin([264, 265]).sum()]}).to_csv(M / "eda_zone_cardinality.csv", index=False)

# figures
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
ax[0, 0].bar(["no tip (0)", "tip (1)"], [(d.y == 0).sum(), (d.y == 1).sum()], color=["#9aa5b1", "#2a6f97"]); ax[0, 0].set_title(f"Train class balance (n={n:,}; pos={d.y.mean():.1%})")
ax[0, 1].hist(d.trip_miles.clip(upper=d.trip_miles.quantile(.99)), bins=60, color="#2a6f97"); ax[0, 1].set_title("trip_miles (clipped at p99 for display)")
ax[0, 2].hist((d.trip_time / 60).clip(upper=(d.trip_time / 60).quantile(.99)), bins=60, color="#2a6f97"); ax[0, 2].set_title("trip_time, minutes (clipped at p99)")
ax[1, 0].hist(d.base_passenger_fare.clip(upper=d.base_passenger_fare.quantile(.99)), bins=60, color="#2a6f97"); ax[1, 0].set_title("base_passenger_fare (clipped at p99)")
ax[1, 1].plot(g_h.pickup_hour, g_h.pos_rate, marker="o", color="#2a6f97"); ax[1, 1].set_title("Tip rate by pickup hour"); ax[1, 1].set_ylim(0, None); ax[1, 1].set_xlabel("hour")
ax[1, 2].plot(g_m.month, g_m.pos_rate, marker="o", color="#2a6f97"); ax[1, 2].set_title("Tip rate by month (train)"); ax[1, 2].set_ylim(0, None); ax[1, 2].tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.savefig(F / "eda_overview.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, b, t in zip(ax[:2], ["miles_bin", "fare_bin"], ["trip_miles decile", "base_passenger_fare decile"]):
    t_ = pd.read_csv(M / f"eda_posrate_by_{b}.csv"); a.plot(range(len(t_)), t_.pos_rate, marker="o", color="#2a6f97"); a.set_title(f"Tip rate by {t}"); a.set_ylim(0, None); a.set_xlabel("decile (low→high)")
ax[2].bar(g_c.hvfhs_license_num, g_c.pos_rate, color="#2a6f97"); ax[2].set_title("Tip rate by company (labels = n)")
for i, r in g_c.reset_index(drop=True).iterrows(): ax[2].text(i, r.pos_rate, f"n={int(r.n):,}", ha="center", va="bottom")
plt.tight_layout(); plt.savefig(F / "eda_posrate_groups.png", dpi=130); plt.close()
print(pd.read_csv(M / "eda_leakage_screen.csv").head(8).to_string()); print(g_c.to_string()); print(g_w.to_string()); print(g_h.to_string())
