"""Build data/data_manifest.csv and data/schema_report.csv from data/raw/*.parquet (metadata only)."""
import hashlib, datetime as dt, csv
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"

def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

rows, schemas = [], {}
for p in sorted(RAW.glob("fhvhv_tripdata_*.parquet")):
    pf = pq.ParquetFile(p)
    sch = pf.schema_arrow
    schemas[p.name] = {f.name: str(f.type) for f in sch}
    rows.append(dict(
        file=p.name, month=p.stem[-7:], source_url=f"{BASE}/{p.name}",
        size_bytes=p.stat().st_size, sha256=sha256(p),
        n_rows=pf.metadata.num_rows, n_cols=len(sch.names), n_row_groups=pf.num_row_groups,
        downloaded_date=dt.date.fromtimestamp(p.stat().st_mtime).isoformat()))
with open(ROOT / "data" / "data_manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

cols = []
for s in schemas.values():
    for c in s:
        if c not in cols: cols.append(c)
with open(ROOT / "data" / "schema_report.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["column"] + list(schemas))
    for c in cols:
        w.writerow([c] + [schemas[n].get(c, "MISSING") for n in schemas])
print(len(rows), "files;", len(cols), "distinct columns")
