"""Per-month label/quality stats from raw parquet via DuckDB (read-only). Writes results/metrics/month_stats.csv.
DuckDB is used because pyarrow 19 cannot read the 2026-07..09 files ('Repetition level histogram size mismatch')."""
from pathlib import Path
import duckdb, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
q = """
select
  '{m}' as month, count(*) as n_rows,
  count(*) filter (where tips is null) as tips_null,
  count(*) filter (where tips < 0) as tips_neg,
  count(*) filter (where tips = 0) as tips_zero,
  count(*) filter (where tips > 0) as tips_pos,
  count(*) filter (where tips > 0) * 1.0 / nullif(count(*) filter (where tips >= 0), 0) as pos_rate,
  max(tips) as tips_max,
  count(*) filter (where trip_miles is null) as miles_null,
  count(*) filter (where trip_time is null) as time_null,
  count(*) filter (where base_passenger_fare is null) as fare_null,
  count(*) filter (where driver_pay is null) as drvpay_null,
  count(*) filter (where on_scene_datetime is null) as onscene_null,
  count(*) filter (where cbd_congestion_fee is null) as cbd_null,
  count(*) filter (where trip_miles <= 0) as miles_le0,
  count(*) filter (where trip_time <= 0) as time_le0,
  count(*) filter (where base_passenger_fare <= 0) as fare_le0,
  count(*) filter (where driver_pay < 0) as drvpay_neg,
  count(*) filter (where dropoff_datetime < pickup_datetime) as dropoff_before_pickup,
  count(*) filter (where pickup_datetime < request_datetime) as pickup_before_request,
  count(*) filter (where pickup_datetime < on_scene_datetime) as pickup_before_onscene,
  count(*) filter (where strftime(pickup_datetime, '%Y-%m') <> '{m}') as pickup_out_of_month,
  count(*) filter (where cbd_congestion_fee > 0) as cbd_fee_nonzero,
  count(*) filter (where abs(date_diff('second', pickup_datetime, dropoff_datetime) - trip_time) > 60) as time_mismatch_gt60s,
  min(pickup_datetime) as pickup_min, max(pickup_datetime) as pickup_max,
  max(PULocationID) as PU_max, max(DOLocationID) as DO_max,
  count(distinct hvfhs_license_num) as n_companies,
  quantile_cont(trip_miles, [0.5, 0.99, 0.999]) as miles_q50_q99_q999,
  max(trip_miles) as miles_max, max(trip_time) as time_max, max(base_passenger_fare) as fare_max
from read_parquet('{p}')
"""
out = []
for p in sorted((ROOT / "data/raw").glob("fhvhv_tripdata_*.parquet")):
    m = p.stem[-7:]
    out.append(duckdb.sql(q.format(m=m, p=p)).df()); print(m, "done", flush=True)
df = pd.concat(out); df.to_csv(ROOT / "results/metrics/month_stats.csv", index=False)
