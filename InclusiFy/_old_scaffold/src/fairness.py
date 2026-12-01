import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from InclusiFy.old_scalfold.config import DEFAULT_THRESHOLD, OUTPUT_DIR
from src.train import FEATURES, model_features


def _group_metrics(frame, group_name, group_value):
    y = frame["account"].astype(int)
    pred = frame["predicted"].astype(int)
    prob = frame["probability"].astype(float)
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    return {"dimension": group_name, "group": str(group_value), "n": len(frame),
            "tpr": tp / (tp + fn) if tp + fn else None,
            "fpr": fp / (fp + tn) if fp + tn else None,
            "calibration_brier": float(brier_score_loss(y, prob)) if y.nunique() > 0 else None,
            "observed_account_rate": float(y.mean()) if len(y) else None,
            "mean_predicted_probability": float(prob.mean()) if len(prob) else None}


def audit_fairness(data, pipeline, threshold=DEFAULT_THRESHOLD):
    train_idx, test_idx = train_test_split(data.index, test_size=0.2, random_state=42,
                                           stratify=data["account"].astype(int))
    audit_model = clone(pipeline)
    audit_model.fit(model_features(data.loc[train_idx]), data.loc[train_idx, "account"].astype(int))
    frame = data.loc[test_idx].copy()
    frame["probability"] = audit_model.predict_proba(model_features(frame))[:, 1]
    frame["predicted"] = frame["probability"] >= threshold
    rows = []
    for field, groups in (("female", {1: "Female", 0: "Male"}),
                          ("urban_rural", {"Rural": "Rural", "Urban": "Urban"})):
        for code, label in groups.items():
            part = frame.loc[frame[field].eq(code)]
            if not part.empty:
                rows.append(_group_metrics(part, field, label))
    result = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_DIR / "fairness_audit.csv", index=False)
    try:
        import matplotlib.pyplot as plt
        metrics = result.set_index(["dimension", "group"])[["tpr", "fpr", "calibration_brier"]]
        ax = metrics.plot(kind="bar", figsize=(8, 4), color=["#0d5946", "#d28e45", "#7d8c84"])
        ax.set_ylabel("Metric value")
        ax.set_title("Group comparison on stratified holdout")
        ax.legend(frameon=False)
        ax.figure.tight_layout()
        ax.figure.savefig(OUTPUT_DIR / "fairness_audit.png", dpi=160)
        plt.close(ax.figure)
    except ImportError:
        pass
    comparisons = []
    for dimension, subset in result.groupby("dimension"):
        if len(subset) < 2:
            continue
        label = "gender" if dimension == "female" else "rural/urban residence"
        tpr_gap = subset["tpr"].max() - subset["tpr"].min()
        fpr_gap = subset["fpr"].max() - subset["fpr"].min()
        brier_gap = subset["calibration_brier"].max() - subset["calibration_brier"].min()
        comparisons.append(f"{label}: TPR gap {tpr_gap:.3f}, FPR gap {fpr_gap:.3f}, Brier-calibration gap {brier_gap:.3f}")
    if comparisons:
        summary = "Observed holdout comparisons ? " + "; ".join(comparisons) + ". These descriptive, threshold-dependent gaps are not a fairness certification."
    else:
        summary = "Insufficient observed holdout groups to compare; provide adequate data for both gender and residence categories."
    (OUTPUT_DIR / "fairness_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return result, summary
