import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score)
from sklearn.inspection import permutation_importance

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
SEED = 42
READY_THRESHOLD = 0.6      # "ready but unbanked" cut-off (headline)
FAIRNESS_THRESHOLD = 0.5   # cut-off used for the fairness audit

# ------------------------------------------------------------------
# Paths: anchored to this file, so it works wherever you run it from
# ------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
PROJECT = HERE / "InclusiFy" if (HERE / "InclusiFy").exists() else HERE
OUT = PROJECT / "outputs"
MODELS = PROJECT / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

candidates = [PROJECT / "data" / "processed" / "model_table.csv",
              HERE / "data" / "processed" / "model_table.csv"]
table_path = next((p for p in candidates if p.exists()), None)
if table_path is None:
    raise SystemExit("Cannot find model_table.csv. Run prep_data.py first.")

df = pd.read_csv(table_path)
print("Loaded:", table_path, df.shape)
print("Outputs will be saved in:", OUT)

# ------------------------------------------------------------------
# Features. saved/borrowed/pay_utilities are NOT used (proxies only).
# ------------------------------------------------------------------
NUM = ["is_female", "age", "educ", "inc_q", "is_rural", "in_workforce", "internet_use"]
CAT = ["economy"]
X, y = df[NUM + CAT], df["account"].astype(int)


def make(model):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CAT)],
        remainder="passthrough")
    return Pipeline([("pre", pre), ("model", model)])


def new_gbm():
    return make(HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300, random_state=SEED))


def wrate(d):
    return (d["account"] * d["wgt"]).sum() / d["wgt"].sum()


# ------------------------------------------------------------------
# 1) Train / test comparison
# ------------------------------------------------------------------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
metrics = {"n_rows": int(len(df)), "base_account_rate": round(float(y.mean()), 3)}

models = {"logistic_regression": make(LogisticRegression(max_iter=2000)),
          "gradient_boosting": new_gbm()}
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    metrics[name] = {
        "roc_auc": round(roc_auc_score(yte, p), 3),
        "pr_auc": round(average_precision_score(yte, p), 3),
        "precision": round(precision_score(yte, pred), 3),
        "recall": round(recall_score(yte, pred), 3),
        "f1": round(f1_score(yte, pred), 3),
    }
    print(name, metrics[name])

# ------------------------------------------------------------------
# 2) Leave-one-country-out: does it work in a country it never saw?
# ------------------------------------------------------------------
loco = {}
for c in sorted(df["economy"].unique()):
    tr, te = df["economy"] != c, df["economy"] == c
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                                       max_iter=300, random_state=SEED)
    m.fit(X.loc[tr, NUM], y[tr])
    loco[c] = round(roc_auc_score(y[te], m.predict_proba(X.loc[te, NUM])[:, 1]), 3)
metrics["leave_one_country_out_auc"] = loco
print("Leave-one-country-out AUC:", loco)

# ------------------------------------------------------------------
# 3) Final model on all data, saved for the app
# ------------------------------------------------------------------
final_model = new_gbm().fit(X, y)
joblib.dump(final_model, MODELS / "access_model.joblib")
with open(MODELS / "feature_info.json", "w") as f:
    json.dump({"numeric": NUM, "categorical": CAT,
               "countries": sorted(df["economy"].unique().tolist())}, f, indent=2)

# ------------------------------------------------------------------
# 4) Drivers (permutation importance on the held-out test set)
# ------------------------------------------------------------------
imp = permutation_importance(models["gradient_boosting"], Xte, yte,
                             scoring="roc_auc", n_repeats=10, random_state=SEED)
drivers = (pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean})
           .sort_values("importance", ascending=False))
drivers.to_csv(OUT / "drivers.csv", index=False)
print("\nTOP DRIVERS (drop in AUC when the feature is scrambled):")
print(drivers.to_string(index=False))

plt.figure(figsize=(7, 4))
plt.barh(drivers["feature"][::-1], drivers["importance"][::-1], color="#0d5946")
plt.xlabel("Importance (drop in AUC)")
plt.title("What drives access to formal finance")
plt.tight_layout()
plt.savefig(OUT / "drivers.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# 5) Honest out-of-fold scores for every person
# ------------------------------------------------------------------
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
df["p_access"] = cross_val_predict(new_gbm(), X, y, cv=cv, method="predict_proba")[:, 1]

# ------------------------------------------------------------------
# 6) Ready-but-unbanked segments
# ------------------------------------------------------------------
unb = df[df["account"] == 0]
print("\nShare of unbanked adults scoring above each cut-off:")
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    print(f"  >= {t}: {(unb['p_access'] >= t).mean():.1%}")

seg_rows, prof_rows = [], []
for c, g in df.groupby("economy"):
    u = g[g["account"] == 0]
    ready = u[u["p_access"] >= READY_THRESHOLD]
    seg_rows.append({
        "country": c,
        "account_rate": round(wrate(g), 3),
        "unbanked_share": round(u["wgt"].sum() / g["wgt"].sum(), 3),
        "ready_share_of_unbanked": round(ready["wgt"].sum() / u["wgt"].sum(), 3) if len(u) else 0,
        "ready_share_of_all_adults": round(ready["wgt"].sum() / g["wgt"].sum(), 3),
        "ready_sample_n": int(len(ready)),
    })
    if len(ready):
        total = ready["wgt"].sum()
        for col, labels in [("is_female", {1: "Female", 0: "Male"}),
                            ("is_rural", {1: "Rural", 0: "Urban"}),
                            ("inc_q", None)]:
            for v, d in ready.groupby(col):
                prof_rows.append({
                    "country": c, "dimension": col,
                    "group": labels[v] if labels else f"Income quintile {int(v)}",
                    "share_of_ready": round(d["wgt"].sum() / total, 3),
                    "n": int(len(d))})

seg = pd.DataFrame(seg_rows).sort_values("ready_share_of_all_adults", ascending=False)
seg.to_csv(OUT / "segments.csv", index=False)
pd.DataFrame(prof_rows).to_csv(OUT / "segment_profiles.csv", index=False)
print(f"\nSEGMENTS (ready = score >= {READY_THRESHOLD}):")
print(seg.to_string(index=False))

# ------------------------------------------------------------------
# 7) Fairness audit (out-of-fold scores)
# ------------------------------------------------------------------
def group_stats(mask, label):
    d = df[mask]
    pred = (d["p_access"] >= FAIRNESS_THRESHOLD).astype(int)
    pos, neg = (d["account"] == 1), (d["account"] == 0)
    return {"group": label, "n": int(len(d)),
            "actual_account_rate": round(d["account"].mean(), 3),
            "avg_predicted": round(d["p_access"].mean(), 3),
            "TPR": round(((pred == 1) & pos).sum() / max(pos.sum(), 1), 3),
            "FPR": round(((pred == 1) & neg).sum() / max(neg.sum(), 1), 3)}

fair = pd.DataFrame([
    group_stats(df.is_female == 1, "female"), group_stats(df.is_female == 0, "male"),
    group_stats(df.is_rural == 1, "rural"), group_stats(df.is_rural == 0, "urban")])
fair.to_csv(OUT / "fairness.csv", index=False)
print("\nFAIRNESS (threshold 0.5):")
print(fair.to_string(index=False))

# ------------------------------------------------------------------
# 8) Save everything the app needs
# ------------------------------------------------------------------
metrics["ready_threshold"] = READY_THRESHOLD
with open(OUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
df.to_csv(OUT / "scored_people.csv", index=False)

print("\nDONE. Saved to:")
for p in sorted(list(OUT.glob("*")) + list(MODELS.glob("*"))):
    print("  ", p.relative_to(PROJECT))