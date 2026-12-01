import pandas as pd
from InclusiFy.old_scalfold.config import DEFAULT_THRESHOLD, OUTPUT_DIR
from src.data_prep import DataSetupError
from src.train import FEATURES, model_features


def build_segments(data, pipeline, threshold=DEFAULT_THRESHOLD):
    unbanked = data.loc[data["account"].eq(0)].copy()
    if unbanked.empty:
        raise DataSetupError("No unbanked rows are available for the opportunity segment.")
    unbanked["access_probability"] = pipeline.predict_proba(model_features(unbanked))[:, 1]
    unbanked["ready_but_unbanked"] = unbanked["access_probability"] >= threshold
    summary_rows, profile_rows = [], []
    for country, part in unbanked.groupby("country", observed=True):
        weight_total = part["survey_weight"].sum()
        ready = part.loc[part["ready_but_unbanked"]]
        ready_weight = ready["survey_weight"].sum()
        summary_rows.append({
            "country": country,
            "unbanked_adults_weighted": float(weight_total),
            "ready_but_unbanked_weighted": float(ready_weight),
            "ready_but_unbanked_share": float(ready_weight / weight_total) if weight_total else None,
            "sample_unbanked_n": int(len(part)),
            "sample_ready_n": int(len(ready)),
            "threshold": float(threshold),
        })
        for field in ("female", "urban_rural", "income_quintile"):
            for group, group_data in ready.groupby(field, dropna=False, observed=True):
                profile_rows.append({"country": country, "dimension": field,
                                     "group": "Missing" if pd.isna(group) else str(group),
                                     "weighted_ready_count": float(group_data["survey_weight"].sum()),
                                     "weighted_share_of_ready": float(group_data["survey_weight"].sum() / ready_weight) if ready_weight else None,
                                     "sample_n": int(len(group_data))})
    summary = pd.DataFrame(summary_rows)
    profiles = pd.DataFrame(profile_rows, columns=["country", "dimension", "group", "weighted_ready_count", "weighted_share_of_ready", "sample_n"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "opportunity_segments.csv", index=False)
    profiles.to_csv(OUTPUT_DIR / "opportunity_profiles.csv", index=False)
    print("Opportunity segments saved. Similarity score is not proof of adoption.")
    return summary, profiles
