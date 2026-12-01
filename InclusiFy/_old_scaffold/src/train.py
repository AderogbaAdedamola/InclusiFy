import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from InclusiFy.old_scalfold.config import DEFAULT_THRESHOLD, MODEL_DIR, OUTPUT_DIR, RANDOM_STATE, TEST_SIZE
from src.data_prep import DataSetupError, load_findex

NUMERIC_FEATURES = ["age"]
CATEGORICAL_FEATURES = ["female", "education", "income_quintile", "employment", "urban_rural", "mobile_phone", "internet", "country"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "account"


def model_features(data):
    """Return model inputs with NumPy missing values, avoiding pandas nullable-scalar issues."""
    X = data[FEATURES].copy()
    X["age"] = pd.to_numeric(X["age"], errors="coerce").astype(float)
    for field in CATEGORICAL_FEATURES:
        X[field] = X[field].astype(object).where(X[field].notna(), np.nan)
    return X


def make_pipeline(model):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("numeric", numeric, NUMERIC_FEATURES),
                              ("categorical", categorical, CATEGORICAL_FEATURES)],
                             remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("preprocess", prep), ("model", model)])


def _metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else None,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "threshold": float(threshold),
        "n": int(len(y_true)),
    }


def _main_estimator():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=180, learning_rate=0.05, num_leaves=15,
                              max_depth=-1, random_state=RANDOM_STATE, verbosity=-1), "LightGBM"
    except ImportError:
        return HistGradientBoostingClassifier(max_iter=160, learning_rate=0.08,
                                              l2_regularization=1.0, random_state=RANDOM_STATE), "HistGradientBoosting (LightGBM fallback)"


def _plot_calibration(y, probabilities, destination):
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    observed, predicted = calibration_curve(y, probabilities, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#66756a", label="Perfect calibration")
    ax.plot(predicted, observed, marker="o", color="#0d5946", label="Holdout predictions")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed account rate", title="Calibration on stratified holdout")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def train_model(data=None, threshold=DEFAULT_THRESHOLD):
    data = load_findex() if data is None else data.copy()
    X, y = model_features(data), data[TARGET].astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise DataSetupError("Model training needs at least two records in each account-target class.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    candidates = [(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE), "LogisticRegression")]
    main_model, main_name = _main_estimator()
    candidates.append((main_model, main_name))
    evaluations = {}
    fitted = {}
    for estimator, name in candidates:
        pipeline = make_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        evaluations[name] = _metrics(y_test, probabilities, threshold)
        fitted[name] = pipeline
    chosen_name = main_name
    chosen = fitted[chosen_name]
    test_probabilities = chosen.predict_proba(X_test)[:, 1]

    loco = {}
    for country in sorted(data["country"].dropna().unique()):
        train_mask = data["country"] != country
        test_mask = ~train_mask
        if y[train_mask].nunique() < 2 or y[test_mask].nunique() < 2:
            loco[country] = {"status": "skipped: held-out or training country contains one target class"}
            continue
        fold_pipeline = make_pipeline(_main_estimator()[0])
        fold_pipeline.fit(X.loc[train_mask], y.loc[train_mask])
        fold_prob = fold_pipeline.predict_proba(X.loc[test_mask])[:, 1]
        loco[country] = _metrics(y.loc[test_mask], fold_prob, threshold)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        _plot_calibration(y_test, test_probabilities, OUTPUT_DIR / "calibration.png")
    except ImportError:
        warnings.warn("matplotlib is unavailable; calibration plot was not written.")

    importance_method = "permutation importance on holdout"
    try:
        result = permutation_importance(chosen, X_test, y_test, n_repeats=5,
                                        random_state=RANDOM_STATE, scoring="roc_auc")
        importance = pd.DataFrame({"feature": FEATURES, "importance": result.importances_mean})
        importance = importance.sort_values("importance", ascending=False)
        importance.to_csv(OUTPUT_DIR / "driver_importance.csv", index=False)
        try:
            import shap
            transformed = chosen.named_steps["preprocess"].transform(X_test.iloc[:min(100, len(X_test))])
            model = chosen.named_steps["model"]
            explainer = shap.Explainer(model, transformed)
            values = explainer(transformed)
            names = chosen.named_steps["preprocess"].get_feature_names_out()
            shap.summary_plot(values, transformed, feature_names=names, show=False)
            import matplotlib.pyplot as plt
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=160)
            plt.close()
            importance_method = "SHAP summary; permutation importance is retained as a fallback"
        except Exception as exc:
            (OUTPUT_DIR / "shap_status.txt").write_text(f"SHAP unavailable or incompatible; using permutation importance. Detail: {exc}\n", encoding="utf-8")
    except Exception as exc:
        importance = pd.DataFrame({"feature": FEATURES, "importance": [np.nan] * len(FEATURES)})
        importance.to_csv(OUTPUT_DIR / "driver_importance.csv", index=False)
        (OUTPUT_DIR / "driver_status.txt").write_text(f"Importance calculation unavailable: {exc}\n", encoding="utf-8")

    final_model = make_pipeline(_main_estimator()[0])
    final_model.fit(X, y)
    joblib.dump(final_model, MODEL_DIR / "access_model.joblib")
    metrics = {
        "target": "account (1=has a formal account, 0=no account)",
        "feature_columns": FEATURES,
        "excluded_target_leakage_fields": ["account_fin", "account_mob", "debit_card", "wage_into_account"],
        "split": {"method": "stratified train/test", "test_size": TEST_SIZE, "random_state": RANDOM_STATE},
        "chosen_model": chosen_name,
        "threshold": threshold,
        "holdout_metrics": evaluations,
        "leave_one_country_out": loco,
        "importance_method": importance_method,
        "calibration_plot": "outputs/calibration.png",
        "limitations": ["Cross-sectional associations, not causal effects.", "A predicted similarity score is not proof of adoption or eligibility."],
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Model: {chosen_name}; holdout metrics: {evaluations[chosen_name]}")
    print(f"Saved: models/access_model.joblib and outputs/metrics.json")
    return final_model, metrics


def top_reasons(pipeline, person, reference_data, top_n=3):
    """Return local input perturbations; these are model sensitivities, not causal explanations."""
    row = model_features(pd.DataFrame([{field: person[field] for field in FEATURES}]))
    base = float(pipeline.predict_proba(row)[0, 1])
    reasons = []
    for field in FEATURES:
        altered = row.copy()
        values = reference_data[field].dropna()
        if values.empty:
            continue
        if field in NUMERIC_FEATURES:
            altered[field] = float(pd.to_numeric(values, errors="coerce").median())
        else:
            modes = values.mode()
            if modes.empty:
                continue
            altered[field] = modes.iloc[0]
        changed = float(pipeline.predict_proba(altered)[0, 1])
        effect = base - changed
        reasons.append({"feature": field, "observed_value": str(row.iloc[0][field]),
                        "local_probability_difference": effect,
                        "direction": "higher modeled access score" if effect > 0 else "lower modeled access score"})
    return sorted(reasons, key=lambda item: abs(item["local_probability_difference"]), reverse=True)[:top_n]

if __name__ == "__main__":
    train_model()
