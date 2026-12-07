#!/usr/bin/env bash
# Download TLC HVFHV monthly parquet files into data/raw/ (read-only afterwards).
# Usage: bash data/download_raw.sh 01 02 ... 09
set -euo pipefail
cd "$(dirname "$0")/raw"
BASE="https://d37ci6vzurychx.cloudfront.net/trip-data"
for m in "$@"; do
  f="fhvhv_tripdata_2026-${m}.parquet"
  [ -f "$f" ] && { echo "skip $f"; continue; }
  curl -fL --retry 3 -C - -o "$f.part" "$BASE/$f" && mv "$f.part" "$f" && chmod a-w "$f"
  echo "done $f"
done
