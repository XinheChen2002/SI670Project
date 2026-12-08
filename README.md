# SI 670 NYC trip tip prediction

Run from the repository root with Python 3.12.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install pandas numpy scikit-learn pyarrow matplotlib duckdb
```

Place the team's cleaned sample at `data/processed/cleaned_sample.parquet`. To
regenerate it from the public TLC files, run the following commands. The raw
files require about 4.6 GB. Check the regenerated sample against the committed
`data/splits/split_manifest.csv` before comparing results with the saved baseline.

```bash
mkdir -p data/raw data/processed
bash data/download_raw.sh 01 02 03 04 05 06 07 08 09
.venv/bin/python src/clean_data.py
```

Run the model scripts with the shared sample. The tree script reads the logistic
regression metrics already in the repository. Rerun `src/logreg.py` first if you
regenerate those metrics.

```bash
.venv/bin/python src/tree_models.py
```

- `results/metrics/tree_grid_val.csv` records every validation trial.
- `results/metrics/tree_metrics.csv` records each selected tree model on validation and test.
- `results/metrics/model_comparison.csv` includes the fare-and-distance baseline and full logistic regression.
- `results/figures/model_comparison.png` plots test F1 and ROC-AUC.

Training uses January–June 2026. July validation F1 selects hyperparameters, with
ROC-AUC breaking ties. The threshold is 0.5 for all models. August–September is
held out for final evaluation.

The random forest reuses the logistic regression one-hot encoder. The
histogram-based gradient boosting model uses the same input features and
handles company, pickup hour, weekday, and zones as categorical features.
Both encoders learn their categories from training rows.

The saved tree results were generated with scikit-learn 1.9.1, pandas 3.1.2,
and NumPy 2.5.5.
