from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUM = ["trip_miles", "duration_s", "wait_s", "base_passenger_fare", "pay_to_fare", "tolls", "bcf", "sales_tax",
       "congestion_surcharge", "airport_fee", "cbd_congestion_fee"]
FLAG = ["shared_request_flag", "shared_match_flag", "access_a_ride_flag", "wav_request_flag", "wav_match_flag"]
CAT = ["hvfhs_license_num", "pickup_hour", "pickup_dow", "PULocationID", "DOLocationID"]
BASELINE = ["base_passenger_fare", "trip_miles"]


def build(d):
    x = d[["trip_miles", "base_passenger_fare", "tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee",
           "cbd_congestion_fee", "hvfhs_license_num", "PULocationID", "DOLocationID"]].copy()
    x["duration_s"] = (d.dropoff_datetime - d.pickup_datetime).dt.total_seconds()
    x["wait_s"] = (d.pickup_datetime - d.request_datetime).dt.total_seconds().clip(lower=0)
    x["pay_to_fare"] = d.driver_pay / d.base_passenger_fare
    x["pickup_hour"] = d.pickup_datetime.dt.hour
    x["pickup_dow"] = d.pickup_datetime.dt.dayofweek
    for f in FLAG:
        x[f] = (d[f] == "Y").astype(int)
    return x


def load():
    d = pd.read_parquet(ROOT / "data/processed/cleaned_sample.parquet")
    x = build(d)
    return {s: (x[d.split == s], d.y[d.split == s]) for s in ["train", "val", "test"]}


def preprocessor(num=NUM, flag=FLAG, cat=CAT):
    return ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), num),
        ("flag", "passthrough", flag),
        ("cat", OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist"), cat),
    ])
