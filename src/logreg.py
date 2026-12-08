import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from features import ROOT, BASELINE, load, preprocessor

S = load()


def scores(m, s):
    x, y = S[s]
    p = m.predict_proba(x)[:, 1]
    h = (p >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, h), precision=precision_score(y, h), recall=recall_score(y, h),
                f1=f1_score(y, h), roc_auc=roc_auc_score(y, p))


grid, best = [], []
for name, cols in [("logreg_baseline", dict(num=BASELINE, flag=[], cat=[])), ("logreg", {})]:
    fits = []
    for C in [0.01, 0.1, 1, 10]:
        for cw in [None, "balanced"]:
            m = make_pipeline(preprocessor(**cols), LogisticRegression(C=C, class_weight=cw, max_iter=2000)).fit(*S["train"])
            r = scores(m, "val")
            grid.append(dict(model=name, C=C, class_weight=str(cw), **r))
            fits.append((r["f1"], m, C, cw))
    _, m, C, cw = max(fits, key=lambda t: t[0])
    for s in ["val", "test"]:
        best.append(dict(model=name, split=s, C=C, class_weight=str(cw), **scores(m, s)))

pd.DataFrame(grid).to_csv(ROOT / "results/metrics/logreg_grid_val.csv", index=False)
best = pd.DataFrame(best)
best.to_csv(ROOT / "results/metrics/logreg_metrics.csv", index=False)
print(best.to_string())
