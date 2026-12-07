"""Clean raw HVFHV months, build label y, draw a reproducible per-month sample, and write the temporal split.

Decisions (docs/decisions.md): temporal split  Jan-Jun = train, Jul = val, Aug-Sep = test;
30万 valid trips in total -> 300,000 / 9 months = 33,333 per month (uniform random among valid trips).
Only objective validity rules are used (no data-learned thresholds). tips is used ONLY to build y and is NOT written to the shared file.

Outputs
  data/processed/cleaned_sample.parquet   row_id, month, split, y, features (no tips)
  data/splits/split_manifest.csv          row_id, month, split, y
  results/metrics/cleaning_log.csv        per-month, per-rule: before / removed / after
  results/metrics/split_summary.csv
Run: .venv/bin/python src/clean_data.py
"""
from pathlib import Path
import duckdb, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 670
N_PER_MONTH = 33_333
SPLIT = {"2026-01": "train", "2026-02": "train", "2026-03": "train", "2026-04": "train", "2026-05": "train",
         "2026-06": "train", "2026-07": "val", "2026-08": "test", "2026-09": "test"}
# Ordered rules; a row is attributed to the FIRST rule it fails, so counts are sequential.
RULES = [
    ("R01_tips_missing_or_negative", "tips is null or tips < 0"),
    ("R02_pickup_dropoff_missing_or_dropoff_before_pickup", "pickup_datetime is null or dropoff_datetime is null or dropoff_datetime < pickup_datetime"),
    ("R03_trip_miles_missing_or_le0", "trip_miles is null or trip_miles <= 0"),
    ("R04_trip_time_missing_or_le0", "trip_time is null or trip_time <= 0"),
    ("R05_base_fare_missing_or_le0", "base_passenger_fare is null or base_passenger_fare <= 0"),
    ("R06_driver_pay_missing_or_negative", "driver_pay is null or driver_pay < 0"),
    ("R07_location_id_missing_or_outside_1_265", "PULocationID is null or DOLocationID is null or PULocationID not between 1 and 265 or DOLocationID not between 1 and 265"),
    ("R08_pickup_not_in_file_month", "strftime(pickup_datetime, '%Y-%m') <> '{m}'"),
    ("R09_company_missing", "hvfhs_license_num is null"),
]
case = "case " + " ".join(f"when ({c}) then {i+1}" for i, (_, c) in enumerate(RULES)) + " else 0 end"
con = duckdb.connect(); con.execute("pragma threads=8")
log, parts = [], []
for p in sorted((ROOT / "data/raw").glob("fhvhv_tripdata_*.parquet")):
    m = p.stem[-7:]
    con.execute(f"""create or replace table base as
      select '{m}:' || file_row_number as row_id, file_row_number, *, {case.format(m=m)} as fail_rule
      from read_parquet('{p}', file_row_number=true)""".replace("{m}", m))
    n0 = con.execute("select count(*) from base").fetchall()[0][0]
    cur = n0
    fails = dict(con.sql("select fail_rule, count(*) from base group by 1").fetchall())
    for i, (name, _) in enumerate(RULES):
        k = fails.get(i + 1, 0); log.append((m, name, cur, k, cur - k)); cur -= k
    # exact duplicate records among valid rows (all raw columns equal; keep the first by file order)
    cols = [r[0] for r in con.sql("describe base").fetchall() if r[0] not in ("row_id", "file_row_number", "fail_rule")]
    con.execute(f"""create or replace table valid as
      select * exclude (dup) from (
        select *, row_number() over (partition by hash({', '.join(cols)}) order by file_row_number) as dup
        from base where fail_rule = 0) where dup = 1""")
    nv = con.execute("select count(*) from valid").fetchall()[0][0]
    log.append((m, "R10_exact_duplicate_record", cur, cur - nv, nv))
    # reproducible uniform sample: smallest hash(row_id, seed)
    con.execute(f"""create or replace table samp as
      select row_id, '{m}' as month, '{SPLIT[m]}' as split, (tips > 0)::int as y,
             * exclude (row_id, file_row_number, fail_rule, tips)
      from valid order by hash(row_id || '#{SEED}') limit {N_PER_MONTH}""")
    parts.append(con.sql("select * from samp").df()); print(m, n0, "->", nv, "valid; sampled", len(parts[-1]), flush=True)

df = pd.concat(parts, ignore_index=True)
df = df.sort_values(["month", "row_id"], key=lambda s: s if s.name != "row_id" else s.str.split(":").str[1].astype(int)).reset_index(drop=True)
assert df.row_id.is_unique
df.to_parquet(ROOT / "data/processed/cleaned_sample.parquet", index=False)
df[["row_id", "month", "split", "y"]].to_csv(ROOT / "data/splits/split_manifest.csv", index=False)
pd.DataFrame(log, columns=["month", "rule", "before", "removed", "after"]).to_csv(ROOT / "results/metrics/cleaning_log.csv", index=False)
s = df.groupby("split").agg(n=("y", "size"), n_pos=("y", "sum"), pos_rate=("y", "mean"), months=("month", lambda x: ",".join(sorted(set(x)))))
s["share"] = s.n / s.n.sum(); s.to_csv(ROOT / "results/metrics/split_summary.csv"); print(s)
