"""Single source of truth for the cleaning rules, sampling and split settings.
Used by src/clean_data.py and notebooks/01_raw_data_and_cleaning_rules.ipynb.
Conditions are SQL; the placeholder {m} is replaced by a SQL expression for the file month
(a quoted literal such as '2026-01' in clean_data.py, or the column name `month` in the notebook)."""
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
    ("R08_pickup_not_in_file_month", "strftime(pickup_datetime, '%Y-%m') <> {m}"),
    ("R09_company_missing", "hvfhs_license_num is null"),
]

def fail_case(m_expr: str) -> str:
    """SQL CASE returning the number (1-based) of the first rule failed, 0 if valid."""
    return "case " + " ".join(f"when ({c.replace('{m}', m_expr)}) then {i+1}" for i, (_, c) in enumerate(RULES)) + " else 0 end"
