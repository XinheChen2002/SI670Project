"""Train and compare Member 3's tree models.
AI assistance (OpenAI Codex):
- evaluate(): drafted the code that computes classification metrics.
- train_grid(): drafted the hyperparameter search, validation-based model
  selection, and held-out test evaluation code.
- plot_comparison(): drafted the F1 and ROC-AUC comparison plot.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from features import CAT, FLAG, NUM, ROOT, load, preprocessor

METRICS_DIR = ROOT / "results/metrics"
FIGURES_DIR = ROOT / "results/figures"
LABELS = {
    "logreg_baseline": "Fare + distance baseline",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Gradient-boosted trees",
}
SEED = 670
THRESHOLD = 0.5


def evaluate(model, x, y):
    probability = model.predict_proba(x)[:, 1]
    predicted = probability >= THRESHOLD
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, probability),
    }


def train_grid(name, encoder, estimator, grid, splits):
    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    train = encoder.fit_transform(x_train)
    val = encoder.transform(x_val)
    trials = []
    best_model = None
    best_score = (-1, -1)
    for params in ParameterGrid(grid):
        model = estimator(**params).fit(train, y_train)
        scores = evaluate(model, val, y_val)
        trial = {"model": name, "parameters": json.dumps(params, sort_keys=True), **scores}
        trials.append(trial)
        print(name, trial["parameters"], f"val F1={scores['f1']:.4f}", flush=True)
        score = (scores["f1"], scores["roc_auc"])
        if score > best_score:
            best_trial, best_model, best_score = trial, model, score

    x_test, y_test = splits["test"]
    test_scores = evaluate(best_model, encoder.transform(x_test), y_test)
    selected = [
        {**best_trial, "split": "val"},
        {"model": name, "parameters": best_trial["parameters"], "split": "test", **test_scores},
    ]
    return trials, selected


def plot_comparison(comparison):
    test = comparison[comparison["split"] == "test"].set_index("model").loc[list(LABELS)]
    colors = ["#8C94A5", "#51658C", "#087E8B", "#6A4C93"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    for ax, metric, title in zip(axes, ("f1", "roc_auc"), ("F1", "ROC-AUC")):
        bars = ax.barh(list(LABELS.values()), test[metric], color=colors, height=0.56)
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=10)
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), title=title, xticks=[0, 0.25, 0.5, 0.75, 1])
        ax.spines[["left", "top", "right", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#E4E7EC")
        ax.set_axisbelow(True)
    axes[1].tick_params(labelleft=False)
    fig.suptitle("Tip prediction on the August–September 2026 test set", fontweight="bold")
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=220)
    plt.close(fig)


def main():
    logreg = pd.read_csv(METRICS_DIR / "logreg_metrics.csv")
    logreg["parameters"] = [
        json.dumps({"C": c, "class_weight": weight}, sort_keys=True)
        for c, weight in zip(logreg["C"], logreg["class_weight"].replace("None", None))
    ]
    splits = load()

    histogram_encoder = ColumnTransformer([
        ("numeric_and_flags", "passthrough", NUM + FLAG),
        ("categorical", OrdinalEncoder(
            min_frequency=30, max_categories=255,
            handle_unknown="use_encoded_value", unknown_value=-1,
        ), CAT),
    ])
    categorical_indices = list(range(len(NUM) + len(FLAG), len(NUM) + len(FLAG) + len(CAT)))
    experiments = [
        (
            "random_forest",
            preprocessor(),
            lambda **params: RandomForestClassifier(
                n_estimators=100, min_samples_leaf=20, max_features=0.1,
                n_jobs=4, random_state=SEED, **params,
            ),
            {"max_depth": [12, 22], "class_weight": [None, "balanced"]},
        ),
        (
            "hist_gradient_boosting",
            histogram_encoder,
            lambda **params: HistGradientBoostingClassifier(
                categorical_features=categorical_indices, early_stopping=False,
                max_iter=150, random_state=SEED, **params,
            ),
            {"max_leaf_nodes": [15, 31], "learning_rate": [0.05, 0.1],
             "class_weight": [None, "balanced"]},
        ),
    ]

    grid_rows, selected_rows = [], []
    with threadpool_limits(limits=4):
        for name, encoder, estimator, grid in experiments:
            trials, selected = train_grid(name, encoder, estimator, grid, splits)
            grid_rows.extend(trials)
            selected_rows.extend(selected)

    selected = pd.DataFrame(selected_rows)
    columns = ["model", "split", "parameters", "accuracy", "precision", "recall", "f1", "roc_auc"]
    comparison = pd.concat([logreg[columns], selected[columns]], ignore_index=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid_rows).to_csv(METRICS_DIR / "tree_grid_val.csv", index=False)
    selected[columns].to_csv(METRICS_DIR / "tree_metrics.csv", index=False)
    comparison.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    plot_comparison(comparison)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
