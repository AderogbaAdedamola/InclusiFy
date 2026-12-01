import numpy as np
import pandas as pd
from InclusiFy.old_scalfold.config import PRIORITY_WEIGHTS, OUTPUT_DIR
from src.data_prep import load_country_indicators


def _minmax(series):
    values = pd.to_numeric(series, errors="coerce")
    low, high = values.min(), values.max()
    if pd.isna(low) or pd.isna(high) or high == low:
        return pd.Series(0.0, index=series.index)
    return (values - low) / (high - low)


def score_countries(segment_summary, indicators=None, weights=None):
    indicators = load_country_indicators() if indicators is None else indicators.copy()
    weights = PRIORITY_WEIGHTS.copy() if weights is None else dict(weights)
    required_weights = set(PRIORITY_WEIGHTS)
    if set(weights) != required_weights:
        raise ValueError(f"Weights must contain exactly: {', '.join(sorted(required_weights))}")
    total_weight = sum(weights.values())
    if total_weight <= 0 or any(value < 0 for value in weights.values()):
        raise ValueError("Priority weights must be non-negative with a positive total.")
    table = segment_summary.merge(indicators, on="country", how="inner", validate="one_to_one")
    required_inputs = ["unbanked_adults_weighted", "ready_but_unbanked_share", "bank_branches_per_100k", "atms_per_100k", "emissions_intensity", "renewable_energy_share"]
    if table.empty or table[required_inputs].isna().any().any():
        raise ValueError("Country priority inputs are incomplete. Supply segment estimates and all required indicator values for every country.")
    table["unbanked_adults_norm"] = _minmax(table["unbanked_adults_weighted"])
    table["ready_share_norm"] = _minmax(table["ready_but_unbanked_share"])
    table["emissions_pressure_norm"] = _minmax(table["emissions_intensity"])
    table["low_renewables_pressure_norm"] = _minmax(-table["renewable_energy_share"])
    table["environmental_pressure_norm"] = table[["emissions_pressure_norm", "low_renewables_pressure_norm"]].mean(axis=1)
    table["branches_gap_norm"] = _minmax(-table["bank_branches_per_100k"])
    table["atms_gap_norm"] = _minmax(-table["atms_per_100k"])
    table["infrastructure_gap_norm"] = table[["branches_gap_norm", "atms_gap_norm"]].mean(axis=1)
    components = {
        "unbanked_adults": "unbanked_adults_norm",
        "ready_share": "ready_share_norm",
        "environmental_pressure": "environmental_pressure_norm",
        "infrastructure_gap": "infrastructure_gap_norm",
    }
    table["priority_score"] = sum(table[col] * weights[key] for key, col in components.items()) / total_weight
    table = table.sort_values("priority_score", ascending=False).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "country_priority.csv", index=False)
    stability = sensitivity_analysis(segment_summary, indicators, weights)
    stability.to_csv(OUTPUT_DIR / "priority_sensitivity.csv", index=False)
    return table, stability


def sensitivity_analysis(segment_summary, indicators=None, weights=None):
    indicators = load_country_indicators() if indicators is None else indicators.copy()
    weights = PRIORITY_WEIGHTS.copy() if weights is None else dict(weights)
    keys = list(PRIORITY_WEIGHTS)
    scenarios = {"default": weights}
    for key in keys:
        for factor, suffix in ((0.75, "lower"), (1.25, "higher")):
            altered = weights.copy()
            altered[key] *= factor
            scenarios[f"{key}_{suffix}"] = altered
    rows = []
    for scenario, scenario_weights in scenarios.items():
        # Avoid recursively invoking sensitivity analysis.
        table = segment_summary.merge(indicators, on="country", how="inner", validate="one_to_one").copy()
        table["unbanked_adults_norm"] = _minmax(table["unbanked_adults_weighted"])
        table["ready_share_norm"] = _minmax(table["ready_but_unbanked_share"])
        table["environmental_pressure_norm"] = (_minmax(table["emissions_intensity"]) + _minmax(-table["renewable_energy_share"])) / 2
        table["infrastructure_gap_norm"] = (_minmax(-table["bank_branches_per_100k"]) + _minmax(-table["atms_per_100k"])) / 2
        cols = {"unbanked_adults": "unbanked_adults_norm", "ready_share": "ready_share_norm",
                "environmental_pressure": "environmental_pressure_norm", "infrastructure_gap": "infrastructure_gap_norm"}
        norm = sum(scenario_weights[key] * table[col] for key, col in cols.items()) / sum(scenario_weights.values())
        table["score"] = norm
        table = table.sort_values("score", ascending=False)
        for rank, (_, row) in enumerate(table.iterrows(), start=1):
            rows.append({"scenario": scenario, "country": row["country"], "rank": rank})
    return pd.DataFrame(rows)
